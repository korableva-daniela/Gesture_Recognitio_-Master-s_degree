# prepare_hand_detector_dataset.py
"""
Предобработка датасета для детектора кисти (2 класса: hand / no_hand).
Формат совместим с HaGRID uint8.
"""

import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import gc
import time
from tqdm import tqdm


def get_memory_usage():
    import psutil
    process = psutil.Process()
    return process.memory_info().rss / 1024 / 1024 / 1024


def format_time(seconds):
    if seconds < 60:
        return f"{seconds:.1f} сек"
    elif seconds < 3600:
        return f"{seconds / 60:.1f} мин"
    else:
        return f"{seconds / 3600:.1f} час"


# ============================================================
# НАСТРОЙКИ
# ============================================================
HAND_PATH = 'data/hand_detector/hand'
NO_HAND_PATH = 'data/hand_detector/no_hand'
OUTPUT_DIR = 'hand_detector_uint8'
IMG_SIZE = (128, 128)
BATCH_SIZE = 1000
TEST_SIZE = 0.2
VAL_SIZE = 0.1
SEED = 42

print("=" * 70)
print(" ПРЕДОБРАБОТКА ДАТАСЕТА ДЛЯ ДЕТЕКТОРА КИСТИ")
print("=" * 70)
print(f"Начальная память: {get_memory_usage():.2f} ГБ")

# ============================================================
# СБОР ПУТЕЙ
# ============================================================
print(f"\nСбор путей...")
start_time = time.time()

hand_images = []
no_hand_images = []

for f in os.listdir(HAND_PATH):
    if f.lower().endswith(('.jpg', '.jpeg', '.png')):
        hand_images.append(os.path.join(HAND_PATH, f))

for f in os.listdir(NO_HAND_PATH):
    if f.lower().endswith(('.jpg', '.jpeg', '.png')):
        no_hand_images.append(os.path.join(NO_HAND_PATH, f))

print(f"  hand:     {len(hand_images):,} изображений")
print(f"  no_hand:  {len(no_hand_images):,} изображений")
print(f"  Всего:    {len(hand_images) + len(no_hand_images):,} изображений")

# Метки: hand=0, no_hand=1
all_paths = hand_images + no_hand_images
all_labels = [0] * len(hand_images) + [1] * len(no_hand_images)

# ============================================================
# РАЗДЕЛЕНИЕ НА TRAIN/VAL/TEST
# ============================================================
print(f"\nРазделение на train/val/test...")
start_time = time.time()

train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
    all_paths, all_labels,
    test_size=TEST_SIZE,
    random_state=SEED,
    stratify=all_labels
)

del all_paths, all_labels
gc.collect()

val_ratio = VAL_SIZE / (1 - TEST_SIZE)
train_paths, val_paths, train_labels, val_labels = train_test_split(
    train_val_paths, train_val_labels,
    test_size=val_ratio,
    random_state=SEED,
    stratify=train_val_labels
)

del train_val_paths, train_val_labels
gc.collect()

print(f"  Train: {len(train_paths):,} изображений")
print(f"  Val:   {len(val_paths):,} изображений")
print(f"  Test:  {len(test_paths):,} изображений")
print(f"Время: {format_time(time.time() - start_time)}")

# ============================================================
# ПАКЕТНАЯ ОБРАБОТКА
# ============================================================
print(f"\nПакетная обработка (uint8, {IMG_SIZE[0]}×{IMG_SIZE[1]})...")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def process_batch(paths, labels, batch_num, subset_name):
    X_batch = []
    y_batch = []

    for path, label in zip(paths, labels):
        img = cv2.imread(path)
        if img is not None:
            img = cv2.resize(img, IMG_SIZE)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = img.astype(np.uint8)
            X_batch.append(img)
            y_batch.append(label)

    X_batch = np.array(X_batch, dtype=np.uint8)
    y_batch = np.array(y_batch)

    batch_file = os.path.join(OUTPUT_DIR, f'X_{subset_name}_batch_{batch_num:04d}.npy')
    label_file = os.path.join(OUTPUT_DIR, f'y_{subset_name}_batch_{batch_num:04d}.npy')

    np.save(batch_file, X_batch)
    np.save(label_file, y_batch)

    return len(X_batch)


for subset_name, paths, labels in [
    ('train', train_paths, train_labels),
    ('val', val_paths, val_labels),
    ('test', test_paths, test_labels)
]:
    print(f"\n  Обработка {subset_name.upper()} ({len(paths):,} изображений)...")

    with tqdm(total=len(paths), desc=subset_name.capitalize(), unit="img", ncols=100) as pbar:
        for i in range(0, len(paths), BATCH_SIZE):
            batch_paths = paths[i:i + BATCH_SIZE]
            batch_labels = labels[i:i + BATCH_SIZE]
            batch_num = i // BATCH_SIZE + 1

            process_batch(batch_paths, batch_labels, batch_num, subset_name)
            pbar.update(len(batch_paths))
            gc.collect()

# ============================================================
# МЕТАДАННЫЕ
# ============================================================
metadata = {
    'img_size': IMG_SIZE,
    'num_classes': 2,
    'train_size': len(train_paths),
    'val_size': len(val_paths),
    'test_size': len(test_paths),
    'train_batches': len(train_paths) // BATCH_SIZE + 1,
    'val_batches': len(val_paths) // BATCH_SIZE + 1,
    'test_batches': len(test_paths) // BATCH_SIZE + 1,
    'batch_size': BATCH_SIZE,
    'data_format': 'uint8',
    'gesture_map': {'hand': 0, 'no_hand': 1},
    'class_counts': {'hand': len(hand_images), 'no_hand': len(no_hand_images)}
}

np.save(os.path.join(OUTPUT_DIR, 'metadata.npy'), metadata)

with open(os.path.join(OUTPUT_DIR, 'gesture_mapping.txt'), 'w') as f:
    f.write("0: hand\n")
    f.write("1: no_hand\n")

print(f"\n{'=' * 70}")
print(" ГОТОВО!")
print("=" * 70)
print(f"  Папка: {OUTPUT_DIR}/")
print(f"  Классы: hand (0), no_hand (1)")
print(f"  Train: {len(train_paths):,}")
print(f"  Val:   {len(val_paths):,}")
print(f"  Test:  {len(test_paths):,}")
print(f"  Формат: uint8, {IMG_SIZE[0]}×{IMG_SIZE[1]}")