# collect_logs.py
"""
Сбор экспериментальных данных для анализа энтропии и запаса логитов.
Запустите этот скрипт и показывайте жесты в разных условиях.
Нажимайте клавиши для маркировки:
  'c' (correct) — модель правильно распознала жест
  'f' (false)   — модель ошиблась или сработала на фон/не руку
  'q'           — выход
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
import csv
import os
from datetime import datetime
from scipy.stats import entropy # Функция энтропии
import warnings

warnings.filterwarnings('ignore')


MODEL_PATH = "models/best_resnet18_128_20260516-155809.pth"
DATA_DIR = 'hagrid_uint8'
OUTPUT_CSV = f'logs_data_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


print("Загрузка модели")
checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)

model = models.resnet18(weights=None)
model.avgpool = nn.AdaptiveAvgPool2d((1, 1))
model.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(512, 512),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(512, checkpoint['num_classes'])
)
model.load_state_dict(checkpoint['model_state_dict'], strict=True)
model = model.to(device)
model.eval()

metadata = np.load(os.path.join(DATA_DIR, 'metadata.npy'), allow_pickle=True).item()
gesture_names = {v: k for k, v in metadata['gesture_map'].items()}
print(f"Классов: {len(gesture_names)}")


transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def preprocess_roi(roi):
    """Преобразует ROI в тензор для модели"""
    if roi.size == 0:
        return None
    resized = cv2.resize(roi, (128, 128))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = transform(rgb)
    return tensor.unsqueeze(0).to(device)


def calculate_metrics(probabilities):
    """
    Вычисляет метрики неопределенности.

    Аргументы:
        probabilities: numpy array вероятностей всех классов

    Возвращает:
        entropy_val: энтропия Шеннона
        margin: запас между top-1 и top-2 вероятностями
        top1_conf: уверенность top-1 класса
        top1_class: индекс top-1 класса
    """
    # Энтропия: H = -sum(p_i * log(p_i))
    # Добавляем маленькое число чтобы избежать log(0)
    eps = 1e-10
    probs_clipped = np.clip(probabilities, eps, 1.0)
    entropy_val = entropy(probs_clipped, base=2)  # в битах

    # Сортируем вероятности по убыванию
    sorted_probs = np.sort(probabilities)[::-1]

    # Запас: разница между top-1 и top-2
    margin = sorted_probs[0] - sorted_probs[1]

    # Top-1 уверенность
    top1_conf = sorted_probs[0]
    top1_class = np.argmax(probabilities)

    return entropy_val, margin, top1_conf, top1_class


def detect_hand(roi):
    """Простая детекция руки через контраст (OTSU)"""
    if roi.size == 0:
        return False, 0

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total_area = roi.shape[0] * roi.shape[1]

    if contours:
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        hand_ratio = area / total_area
        has_hand = 0.15 < hand_ratio < 0.8
        return has_hand, hand_ratio * 100

    return False, 0



print(f"\nСоздание файла: {OUTPUT_CSV}")
with open(OUTPUT_CSV, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow([
        'timestamp', 'label', 'predicted_class', 'predicted_gesture',
        'confidence', 'entropy', 'margin', 'has_hand', 'hand_fill_percent'
    ])

print("\n" + "=" * 70)
print(" СБОР ДАННЫХ ДЛЯ АНАЛИЗА")
print("=" * 70)
print("\nИНСТРУКЦИЯ:")
print("  Показывайте жесты в разных условиях:")
print("    - Разное освещение (яркое, тусклое)")
print("    - Разные фоны (однородный, текстурированный)")
print("    - Разные жесты (все 18 классов)")
print("    - Фон без руки (ложные срабатывания)")
print("    - Разные ракурсы и расстояния")
print("\nМАРКИРОВКА:")
print("  Нажимайте 'c' когда модель ПРАВИЛЬНО распознала жест")
print("  Нажимайте 'f' когда модель ОШИБЛАСЬ или сработала на фон")
print("  Нажимайте 'q' для выхода")
print("=" * 70)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Ошибка: камера не найдена!")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Статистика сбора
stats = {'correct': 0, 'false': 0}
last_prediction = {
    'conf': 0, 'entropy': 0, 'margin': 0,
    'class': -1, 'gesture': '', 'has_hand': False, 'fill': 0
}

ROI_SIZE = 280

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    # ROI
    x1 = w // 2 - ROI_SIZE // 2
    y1 = h // 2 - ROI_SIZE // 2
    x2 = x1 + ROI_SIZE
    y2 = y1 + ROI_SIZE

    x1 = max(0, x1);
    y1 = max(0, y1)
    x2 = min(w, x2);
    y2 = min(h, y2)

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame, "ROI", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    roi = frame[y1:y2, x1:x2]

    if roi.size > 0:
        has_hand, fill_percent = detect_hand(roi)

        input_data = preprocess_roi(roi)

        if input_data is not None:
            with torch.no_grad():
                outputs = model(input_data)
                probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()

            entropy_val, margin, conf, class_id = calculate_metrics(probs)
            gesture = gesture_names.get(class_id, f"CLS{class_id}")

            # Сохраняем последнее предсказание
            last_prediction = {
                'conf': conf, 'entropy': entropy_val, 'margin': margin,
                'class': class_id, 'gesture': gesture,
                'has_hand': has_hand, 'fill': fill_percent
            }

            # Отображение информации
            y_text = 60
            cv2.putText(frame, f"Pred: {gesture}", (10, y_text),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            y_text += 30
            cv2.putText(frame, f"Conf: {conf:.3f}", (10, y_text),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            y_text += 25
            cv2.putText(frame, f"Entropy: {entropy_val:.3f}", (10, y_text),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            y_text += 25
            cv2.putText(frame, f"Margin: {margin:.3f}", (10, y_text),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            y_text += 25
            cv2.putText(frame, f"Hand: {'YES' if has_hand else 'NO'} ({fill_percent:.1f}%)",
                        (10, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0) if has_hand else (0, 0, 255), 1)

            # Цвет рамки зависит от наличия руки
            border_color = (0, 255, 0) if has_hand else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), border_color, 2)

    # Статистика сбора
    cv2.putText(frame, f"Correct: {stats['correct']} | False: {stats['false']}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(frame, "C=Correct | F=False | Q=Quit", (w - 350, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow("Data Collection", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    elif key in [ord('c'), ord('f')]:
        label = 'correct' if key == ord('c') else 'false'
        stats[label] += 1

        # Записываем в CSV
        with open(OUTPUT_CSV, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().isoformat(),
                label,
                last_prediction['class'],
                last_prediction['gesture'],
                last_prediction['conf'],
                last_prediction['entropy'],
                last_prediction['margin'],
                last_prediction['has_hand'],
                last_prediction['fill']
            ])

        # Новый расширенный вывод
        if label == 'false':
            print(f"[{stats['correct'] + stats['false']}] FALSE: {last_prediction['gesture']} | "
                  f"conf={last_prediction['conf']:.3f} | "
                  f"entropy={last_prediction['entropy']:.3f} | "
                  f"margin={last_prediction['margin']:.3f} | "
                  f"has_hand={last_prediction['has_hand']} | "
                  f"fill={last_prediction['fill']:.1f}%")

            if last_prediction['entropy'] < 0.1:
                print(f"  ⚠️ ЛОЖНОЕ с ИДЕАЛЬНОЙ уверенностью! Запомните что показывали!")
        else:
            print(f"[{stats['correct'] + stats['false']}] CORRECT: {last_prediction['gesture']} | "
                  f"conf={last_prediction['conf']:.3f} | "
                  f"entropy={last_prediction['entropy']:.3f} | "
                  f"margin={last_prediction['margin']:.3f}")

cap.release()
cv2.destroyAllWindows()

print("\n" + "=" * 70)
print(" СБОР ЗАВЕРШЕН")
print("=" * 70)
print(f"Всего записей: {stats['correct'] + stats['false']}")
print(f"  Correct: {stats['correct']}")
print(f"  False:   {stats['false']}")
print(f"Файл сохранен: {OUTPUT_CSV}")