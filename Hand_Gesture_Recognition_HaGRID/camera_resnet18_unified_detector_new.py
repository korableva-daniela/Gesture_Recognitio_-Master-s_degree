# camera_final.py
"""
ФИНАЛЬНЫЙ МОДУЛЬ КАМЕРЫ С ДЕТЕКТОРОМ КИСТИ
Цепочка: Детектор кисти → Модель жестов (19 классов)
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from collections import deque, Counter
from scipy.stats import entropy
import os
import gc
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# НАСТРОЙКИ
# ============================================================
HAND_DETECTOR_PATH = "models/best_hand_detector_unfrozen_20260707-134859.pth"
GESTURE_MODEL_PATH = "models/best_resnet18_19class_20260703-141856.pth"
DATA_DIR = 'hagrid_uint8'

# Пороги фильтрации
ENTROPY_THRESHOLD = 0.30
MARGIN_THRESHOLD = 0.29

# Стабилизация
STABILITY_THRESHOLD = 0.7
BUFFER_SIZE = 10
MIN_BUFFER = 5
ROI_SIZE = 280
HAND_CONFIDENCE_THRESHOLD = 0.8  # Порог уверенности детектора кисти
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ============================================================
# ТРАНСФОРМАЦИЯ
# ============================================================
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ============================================================
# ЗАГРУЗКА ДЕТЕКТОРА КИСТИ (2 класса)
# ============================================================
print("=" * 60)
print("ЗАГРУЗКА ДЕТЕКТОРА КИСТИ")
print("=" * 60)

hand_checkpoint = torch.load(HAND_DETECTOR_PATH, map_location=device, weights_only=False)
hand_detector = models.resnet18(weights=None)
hand_detector.avgpool = nn.AdaptiveAvgPool2d((1, 1))
hand_detector.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(512, 512),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(512, 2)
)
hand_detector.load_state_dict(hand_checkpoint['model_state_dict'], strict=True)
hand_detector = hand_detector.to(device)
hand_detector.eval()
print(f"✓ Детектор загружен (точность: {hand_checkpoint['val_acc']:.2f}%)")

# ============================================================
# ЗАГРУЗКА МОДЕЛИ ЖЕСТОВ (19 классов)
# ============================================================
print("=" * 60)
print("ЗАГРУЗКА МОДЕЛИ ЖЕСТОВ (19 классов)")
print("=" * 60)

gesture_checkpoint = torch.load(GESTURE_MODEL_PATH, map_location=device, weights_only=False)
gesture_model = models.resnet18(weights=None)
gesture_model.avgpool = nn.AdaptiveAvgPool2d((1, 1))
gesture_model.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(512, 512),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(512, 19)
)
gesture_model.load_state_dict(gesture_checkpoint['model_state_dict'], strict=True)
gesture_model = gesture_model.to(device)
gesture_model.eval()
print(f"✓ Модель жестов загружена ({gesture_checkpoint['num_classes']} классов)")

# ============================================================
# ЗАГРУЗКА ЖЕСТОВ
# ============================================================
metadata = np.load(os.path.join(DATA_DIR, 'metadata.npy'), allow_pickle=True).item()
gesture_names = {v: k for k, v in metadata['gesture_map'].items()}
gesture_names[18] = "unknown"
print(f"✓ Жесты загружены: {len(gesture_names)} классов")

# ============================================================
# ФУНКЦИИ
# ============================================================
def calculate_metrics(probabilities):
    eps = 1e-10
    probs_clipped = np.clip(probabilities, eps, 1.0)
    entropy_val = entropy(probs_clipped, base=2)
    sorted_probs = np.sort(probabilities)[::-1]
    margin = sorted_probs[0] - sorted_probs[1]
    top1_conf = sorted_probs[0]
    top1_class = np.argmax(probabilities)
    return entropy_val, margin, top1_conf, top1_class


def preprocess_roi(roi):
    if roi.size == 0:
        return None
    resized = cv2.resize(roi, (128, 128))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = transform(rgb)
    return tensor.unsqueeze(0).to(device)


def detect_hand_nn(roi):
    """Детектор кисти на основе нейросети"""
    input_data = preprocess_roi(roi)
    if input_data is None:
        return False, 0.0
    with torch.no_grad():
        outputs = hand_detector(input_data)
        probs = torch.softmax(outputs, dim=1)[0]
        is_hand = torch.argmax(probs).item() == 0  # 0 = hand
        confidence = probs[0].item() if is_hand else probs[1].item()
    return is_hand, confidence


# ============================================================
# ОСНОВНОЙ ЦИКЛ
# ============================================================
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Не удалось открыть камеру")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\n" + "=" * 60)
    print("КАМЕРА ГОТОВА (Детектор кисти + 19 классов)")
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

        roi_size = ROI_SIZE
        x1 = w // 2 - roi_size // 2
        y1 = h // 2 - roi_size // 2
        x2 = x1 + roi_size
        y2 = y1 + roi_size

        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(w, x2); y2 = min(h, y2)

        roi = frame[y1:y2, x1:x2]

        if roi.size > 0:
            has_hand, hand_conf = detect_hand_nn(roi)

            # Цвет рамки и решение
            hand_detected = has_hand and hand_conf > HAND_CONFIDENCE_THRESHOLD

            if hand_detected:
                border_color = (0, 255, 0)
                status_text = f"HAND ({hand_conf:.1%})"
            else:
                border_color = (0, 0, 255)
                status_text = f"NO HAND ({hand_conf:.1%})"

            cv2.rectangle(frame, (x1, y1), (x2, y2), border_color, 2)
            cv2.putText(frame, status_text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, border_color, 2)

            if hand_detected:
                input_data = preprocess_roi(roi)

                if input_data is not None:
                    with torch.no_grad():
                        outputs = gesture_model(input_data)
                        probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()

                    entropy_val, margin, confidence, class_id = calculate_metrics(probs)
                    gesture = gesture_names.get(class_id, "?")

                    if (entropy_val < ENTROPY_THRESHOLD and
                        margin > MARGIN_THRESHOLD and
                        class_id != 18):
                        prediction_buffer.append(class_id)
                    elif confidence < 0.3:
                        prediction_buffer.clear()

                    if len(prediction_buffer) >= MIN_BUFFER:
                        counter = Counter(prediction_buffer)
                        most_common = counter.most_common(1)[0]
                        stability = most_common[1] / len(prediction_buffer)

                        if stability >= STABILITY_THRESHOLD:
                            current_gesture = gesture_names.get(most_common[0], "?")
                            current_confidence = confidence

                    if class_id == 18:
                        cv2.putText(frame, "UNKNOWN", (w // 2 - 100, h - 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 165, 255), 4)
                    elif current_gesture != "---":
                        color = (0, 255, 0) if current_confidence > 0.85 else (0, 255, 255)
                        cv2.putText(frame, current_gesture, (w // 2 - 100, h - 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 2.5, color, 4)
                        cv2.putText(frame, f"{current_confidence:.1%}", (w // 2 - 60, h - 15),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                    else:
                        cv2.putText(frame, "WAITING", (w // 2 - 80, h - 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 165, 255), 3)

                    cv2.putText(frame, f"Gesture: {gesture}", (10, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (0, 165, 255) if class_id == 18 else (255, 255, 255), 1)
                    cv2.putText(frame, f"Conf: {confidence:.2f}  Ent: {entropy_val:.2f}  Marg: {margin:.2f}",
                                (10, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

                    if show_details:
                        y = 160
                        cv2.putText(frame, "TOP-3:", (10, y),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                        top3 = np.argsort(probs)[-3:][::-1]
                        for i, idx in enumerate(top3):
                            y += 22
                            name = gesture_names.get(idx, f"CLS{idx}")
                            prob = probs[idx]
                            color = (0, 255, 0) if idx == class_id else (150, 150, 150)
                            if idx == 18:
                                color = (255, 165, 0)
                            cv2.putText(frame, f"{i+1}. {name}: {prob:.2f}", (10, y),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            else:

                prediction_buffer.clear()
                current_gesture = "---"

        cv2.putText(frame, f"Buffer: {len(prediction_buffer)}/{BUFFER_SIZE}", (w - 150, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        cv2.putText(frame, "DETECTOR + 19 CLASS", (w - 200, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        cv2.imshow("Gesture Recognition (Final)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            prediction_buffer.clear()
            current_gesture = "---"
            print("🔄 Сброшено")
        elif key == ord('d'):
            show_details = not show_details
            print(f"Детали: {'ВКЛ' if show_details else 'ВЫКЛ'}")

    cap.release()
    cv2.destroyAllWindows()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("\n✓ Программа завершена (память очищена)")

if __name__ == "__main__":
    main()