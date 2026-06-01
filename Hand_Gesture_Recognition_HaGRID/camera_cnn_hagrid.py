# camera_cnn_hagrid.py
"""
УНИФИЦИРОВАННЫЙ МОДУЛЬ КАМЕРЫ ДЛЯ 3-БЛОЧНОЙ CNN (HAGRID)
Интерфейс совпадает с camera_resnet18_unified.py и camera_cnn_unified.py
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
from collections import deque, Counter
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# НАСТРОЙКИ (КАК В ОСТАЛЬНЫХ СКРИПТАХ)
# ============================================================
MODEL_PATH = "models/best_model_hagrid_20260515-132410.pth"  # Замените на свой файл!
DATA_DIR = 'hagrid_uint8'
CONFIDENCE_THRESHOLD = 0.6        # Порог уверенности
STABILITY_THRESHOLD = 0.7         # Порог стабильности 70%
BUFFER_SIZE = 10                  # Размер буфера
MIN_BUFFER = 5                    # Минимум кадров
ROI_SIZE = 280                    # Размер ROI

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ============================================================
# ЗАГРУЗКА МОДЕЛИ
# ============================================================
print("=" * 60)
print("ЗАГРУЗКА МОДЕЛИ")
print("=" * 60)

# Импортируем архитектуру из обучающего скрипта
from new_CNN_HaGRid_3_block_no_bag import ThreeBlockGestureCNN

checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
print(f"Загрузка: {MODEL_PATH}")
print(f"✓ Модель загружена")

model = ThreeBlockGestureCNN(num_classes=checkpoint['num_classes']).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print(f"  Ожидает на вход: (1, 3, 128, 128) RGB")
print(f"  Размер: 128x128")
print(f"  Каналов: 3 (RGB)")

# ============================================================
# ЗАГРУЗКА ЖЕСТОВ
# ============================================================
metadata = np.load(os.path.join(DATA_DIR, 'metadata.npy'), allow_pickle=True).item()
gesture_names = {v: k for k, v in metadata['gesture_map'].items()}
print(f"✓ Жесты загружены: {len(gesture_names)} классов")
print(f"  {list(gesture_names.values())}")

# ============================================================
# ПРЕДОБРАБОТКА ДЛЯ 3-БЛОЧНОЙ CNN (RGB, [0,1])
# ============================================================
def preprocess_roi(roi):
    """Преобразует ROI в формат, который ожидает CNN"""
    if roi.size == 0:
        return None

    resized = cv2.resize(roi, (128, 128))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    normalized = rgb.astype(np.float32) / 255.0
    tensor = torch.from_numpy(normalized).permute(2, 0, 1).unsqueeze(0)
    return tensor.to(device)


# ============================================================
# ОСНОВНОЙ ЦИКЛ (ИНТЕРФЕЙС КАК В ОСТАЛЬНЫХ)
# ============================================================
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Не удалось открыть камеру")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\n" + "=" * 60)
    print("КАМЕРА ГОТОВА")
    print("=" * 60)
    print("УПРАВЛЕНИЕ:")
    print("  'q' - выход")
    print("  'r' - сброс")
    print("  'd' - показать детали")
    print("=" * 60)

    prediction_buffer = deque(maxlen=BUFFER_SIZE)
    current_gesture = "---"
    current_confidence = 0
    show_details = True

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        # ROI для руки
        roi_size = ROI_SIZE
        x1 = w // 2 - roi_size // 2
        y1 = h // 2 - roi_size // 2
        x2 = x1 + roi_size
        y2 = y1 + roi_size

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, "HAND AREA", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        roi = frame[y1:y2, x1:x2]

        if roi.size > 0:
            # === ВСЕГДА делаем предсказание ===
            input_data = preprocess_roi(roi)

            if input_data is not None:
                with torch.no_grad():
                    outputs = model(input_data)
                    probs = torch.softmax(outputs, dim=1)[0]
                    confidence, class_id = torch.max(probs, 0)
                    confidence = confidence.item()
                    class_id = class_id.item()
                    predictions = probs.cpu().numpy()

                # Стабилизация
                if confidence > CONFIDENCE_THRESHOLD:
                    prediction_buffer.append(class_id)

                    if len(prediction_buffer) >= MIN_BUFFER:
                        counter = Counter(prediction_buffer)
                        most_common = counter.most_common(1)[0]
                        stability = most_common[1] / len(prediction_buffer)

                        if stability >= STABILITY_THRESHOLD:
                            gesture = gesture_names.get(most_common[0], "?")
                            current_gesture = gesture
                            current_confidence = confidence
                else:
                    if confidence < 0.3:
                        prediction_buffer.clear()

                # Отображение результата
                if current_gesture != "---" and current_confidence > 0.7:
                    color = (0, 255, 0) if current_confidence > 0.85 else (0, 255, 255)
                    cv2.putText(frame, current_gesture, (w // 2 - 100, h - 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 2.5, color, 4)
                    cv2.putText(frame, f"{current_confidence:.1%}", (w // 2 - 60, h - 15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                else:
                    cv2.putText(frame, "WAITING", (w // 2 - 80, h - 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 165, 255), 3)

                # Текущее предсказание
                cv2.putText(frame, f"Current: {gesture_names.get(class_id, '?')}", (10, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                cv2.putText(frame, f"Conf: {confidence:.2f}", (10, 125),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

                # Детали топ-3
                if show_details:
                    y = 160
                    cv2.putText(frame, "TOP-3:", (10, y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                    top3 = np.argsort(predictions)[-3:][::-1]
                    for i, idx in enumerate(top3):
                        y += 22
                        name = gesture_names.get(idx, f"CLS{idx}")
                        prob = predictions[idx]
                        cv2.putText(frame, f"{i + 1}. {name}: {prob:.2f}", (10, y),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                                    (0, 255, 0) if idx == class_id else (150, 150, 150), 1)

        # Информация
        cv2.putText(frame, f"Buffer: {len(prediction_buffer)}/{BUFFER_SIZE}", (w - 150, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        cv2.putText(frame, "CNN 3-BLOCK (HaGRID)", (w - 150, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        cv2.imshow("Gesture Recognition", frame)

        # Обработка клавиш
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            prediction_buffer.clear()
            current_gesture = "---"
            current_confidence = 0
            print("🔄 Сброшено")
        elif key == ord('d'):
            show_details = not show_details
            print(f"Детали: {'ВКЛ' if show_details else 'ВЫКЛ'}")

    cap.release()
    cv2.destroyAllWindows()
    print("\n✓ Программа завершена")


if __name__ == "__main__":
    main()