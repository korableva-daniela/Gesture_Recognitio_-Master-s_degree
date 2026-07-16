# collect_logs_v2.py
"""
Сбор логов для финальной модели (детектор кисти + 19 классов).
Нажимайте:
  'c' — модель правильно распознала жест (один из 18)
  'u' — модель правильно сказала unknown (чужой жест, фон, предмет)
  'f' — модель ошиблась (назвала жест, когда его нет, или наоборот)
  'q' — выход
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
import csv
import os
from datetime import datetime
from scipy.stats import entropy
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# НАСТРОЙКИ
# ============================================================
HAND_DETECTOR_PATH = "models/best_hand_detector_20260705-144845.pth"
GESTURE_MODEL_PATH = "models/best_resnet18_19class_20260703-141856.pth"
DATA_DIR = 'hagrid_uint8'
OUTPUT_CSV = f'logs_data_v2_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================
# ЗАГРУЗКА МОДЕЛЕЙ
# ============================================================
print("Загрузка детектора кисти...")
hand_ckpt = torch.load(HAND_DETECTOR_PATH, map_location=device, weights_only=False)
hand_detector = models.resnet18(weights=None)
hand_detector.avgpool = nn.AdaptiveAvgPool2d((1, 1))
hand_detector.fc = nn.Sequential(
    nn.Dropout(0.3), nn.Linear(512, 512), nn.ReLU(),
    nn.Dropout(0.2), nn.Linear(512, 2)
)
hand_detector.load_state_dict(hand_ckpt['model_state_dict'], strict=True)
hand_detector = hand_detector.to(device)
hand_detector.eval()

print("Загрузка модели жестов (19 классов)...")
gesture_ckpt = torch.load(GESTURE_MODEL_PATH, map_location=device, weights_only=False)
gesture_model = models.resnet18(weights=None)
gesture_model.avgpool = nn.AdaptiveAvgPool2d((1, 1))
gesture_model.fc = nn.Sequential(
    nn.Dropout(0.3), nn.Linear(512, 512), nn.ReLU(),
    nn.Dropout(0.2), nn.Linear(512, 19)
)
gesture_model.load_state_dict(gesture_ckpt['model_state_dict'], strict=True)
gesture_model = gesture_model.to(device)
gesture_model.eval()

# Жесты
metadata = np.load(os.path.join(DATA_DIR, 'metadata.npy'), allow_pickle=True).item()
gesture_names = {v: k for k, v in metadata['gesture_map'].items()}
gesture_names[18] = "unknown"
print(f"Классов: {len(gesture_names)}")

# Трансформация
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ============================================================
# ФУНКЦИИ
# ============================================================
def preprocess_roi(roi):
    if roi.size == 0:
        return None
    resized = cv2.resize(roi, (128, 128))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return transform(rgb).unsqueeze(0).to(device)


def calculate_metrics(probabilities):
    eps = 1e-10
    probs_clipped = np.clip(probabilities, eps, 1.0)
    entropy_val = entropy(probs_clipped, base=2)
    sorted_probs = np.sort(probabilities)[::-1]
    margin = sorted_probs[0] - sorted_probs[1]
    top1_conf = sorted_probs[0]
    top1_class = np.argmax(probabilities)
    return entropy_val, margin, top1_conf, top1_class


def detect_hand_nn(roi):
    input_data = preprocess_roi(roi)
    if input_data is None:
        return False, 0.0
    with torch.no_grad():
        outputs = hand_detector(input_data)
        probs = torch.softmax(outputs, dim=1)[0]
        is_hand = torch.argmax(probs).item() == 0
        confidence = probs[0].item() if is_hand else probs[1].item()
    return is_hand, confidence


# ============================================================
# CSV
# ============================================================
print(f"\nСоздание файла: {OUTPUT_CSV}")
with open(OUTPUT_CSV, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow([
        'timestamp', 'label', 'predicted_class', 'predicted_gesture',
        'confidence', 'entropy', 'margin',
        'hand_detected', 'hand_conf'
    ])

# ============================================================
# ОСНОВНОЙ ЦИКЛ
# ============================================================
print("\n" + "=" * 70)
print(" СБОР ЛОГОВ v2 (Детектор кисти + 19 классов)")
print("=" * 70)
print("\nМАРКИРОВКА:")
print("  'c' — модель правильно назвала жест (классы 0-17)")
print("  'u' — модель правильно сказала unknown (класс 18)")
print("  'f' — модель ошиблась")
print("  'q' — выход")
print("=" * 70)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Ошибка: камера не найдена!")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

stats = {'correct': 0, 'unknown': 0, 'false': 0}
last_prediction = {}
ROI_SIZE = 280

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    x1 = w // 2 - ROI_SIZE // 2
    y1 = h // 2 - ROI_SIZE // 2
    x2, y2 = x1 + ROI_SIZE, y1 + ROI_SIZE
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    roi = frame[y1:y2, x1:x2]

    if roi.size > 0:
        has_hand, hand_conf = detect_hand_nn(roi)

        border_color = (0, 255, 0) if has_hand else (0, 0, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), border_color, 2)
        cv2.putText(frame, f"HAND: {has_hand} ({hand_conf:.2f})", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, border_color, 2)

        if has_hand:
            input_data = preprocess_roi(roi)
            if input_data is not None:
                with torch.no_grad():
                    outputs = gesture_model(input_data)
                    probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()

                entropy_val, margin, conf, class_id = calculate_metrics(probs)
                gesture = gesture_names.get(class_id, "?")

                last_prediction = {
                    'conf': conf, 'entropy': entropy_val, 'margin': margin,
                    'class': class_id, 'gesture': gesture,
                    'has_hand': has_hand, 'hand_conf': hand_conf
                }

                y_text = 60
                cv2.putText(frame, f"Pred: {gesture}", (10, y_text),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 165, 255) if class_id == 18 else (255, 255, 255), 2)
                y_text += 30
                cv2.putText(frame, f"Conf: {conf:.3f}  Ent: {entropy_val:.3f}  Marg: {margin:.3f}",
                            (10, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        else:
            last_prediction = {
                'conf': 0, 'entropy': 0, 'margin': 0,
                'class': -1, 'gesture': 'no_hand',
                'has_hand': False, 'hand_conf': hand_conf
            }
            cv2.putText(frame, "NO HAND", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # Статистика
    cv2.putText(frame, f"C: {stats['correct']} | U: {stats['unknown']} | F: {stats['false']}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(frame, "C=Correct | U=Unknown | F=False | Q=Quit", (w - 400, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow("Data Collection v2", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    elif key in [ord('c'), ord('u'), ord('f')]:
        label = {'c': 'correct', 'u': 'unknown', 'f': 'false'}[chr(key)]
        stats[label] += 1

        with open(OUTPUT_CSV, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().isoformat(),
                label,
                last_prediction.get('class', -1),
                last_prediction.get('gesture', ''),
                last_prediction.get('conf', 0),
                last_prediction.get('entropy', 0),
                last_prediction.get('margin', 0),
                last_prediction.get('has_hand', False),
                last_prediction.get('hand_conf', 0)
            ])

        print(f"[{sum(stats.values())}] {label.upper()}: {last_prediction.get('gesture', '?')} "
              f"(ent={last_prediction.get('entropy', 0):.3f}, marg={last_prediction.get('margin', 0):.3f})")

cap.release()
cv2.destroyAllWindows()

print("\n" + "=" * 70)
print(" СБОР ЗАВЕРШЁН")
print("=" * 70)
print(f"Всего: {sum(stats.values())}")
print(f"  Correct: {stats['correct']}")
print(f"  Unknown: {stats['unknown']}")
print(f"  False:   {stats['false']}")
print(f"Файл: {OUTPUT_CSV}")