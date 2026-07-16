# prepare_unknown_hagrid_format.py
"""
Предобработка unknown_28k в формат, совместимый с HaGRID.
Создаёт структуру: unknown_hagrid_uint8/
"""

import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import gc
import time
from datetime import datetime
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
UNKNOWN_PATH = 'data/unknown_28k'
OUTPUT_DIR = 'unknown_hagrid_uint8'
IMG_SIZE = (128, 128)
BATCH_SIZE = 1000
TEST_SIZE = 0.2
VAL_SIZE = 0.1
SEED = 42

print("=" * 70)
print(" ПРЕДОБРАБОТКА UNKNOWN В ФОРМАТ HAGRID")
print("=" * 70)
print(f"Начальная память: {get_memory_usage():.2f} ГБ")

# ============================================================
# СБОР ПУТЕЙ
# ============================================================
print(f"\nСбор путей из {UNKNOWN_PATH}...")
start_time = time.time()

all_image_paths = []
for f in os.listdir(UNKNOWN_PATH):
    if f.lower().endswith(('.jpg', '.jpeg', '.png')):
        all_image_paths.append(os.path.join(UNKNOWN_PATH, f))

total_images = len(all_image_paths)
print(f"Найдено изображений: {total_images:,}")
print(f"Время сбора: {format_time(time.time() - start_time)}")

# Все имеют метку 0 (один класс — unknown)
all_labels = [0] * total_images

# ============================================================
# РАЗДЕЛЕНИЕ НА TRAIN/VAL/TEST
# ============================================================
print(f"\nРазделение на train/val/test...")
start_time = time.time()

train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
    all_image_paths, all_labels,
    test_size=TEST_SIZE,
    random_state=SEED,
    stratify=all_labels
)

del all_image_paths, all_labels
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
print(f"Время разделения: {format_time(time.time() - start_time)}")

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
    total_batches = len(paths) // BATCH_SIZE + 1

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
    'num_classes': 1,  # Один класс — unknown
    'train_size': len(train_paths),
    'val_size': len(val_paths),
    'test_size': len(test_paths),
    'train_batches': len(train_paths) // BATCH_SIZE + 1,
    'val_batches': len(val_paths) // BATCH_SIZE + 1,
    'test_batches': len(test_paths) // BATCH_SIZE + 1,
    'batch_size': BATCH_SIZE,
    'data_format': 'uint8',
    'gesture_map': {'unknown': 0},
    'class_counts': {'unknown': total_images}
}

np.save(os.path.join(OUTPUT_DIR, 'metadata.npy'), metadata)

with open(os.path.join(OUTPUT_DIR, 'gesture_mapping.txt'), 'w') as f:
    f.write("0: unknown\n")

print(f"\n{'=' * 70}")
print(" ГОТОВО!")
print("=" * 70)
print(f"  Папка: {OUTPUT_DIR}/")
print(f"  Класс: unknown (1 класс)")
print(f"  Train: {len(train_paths):,}")
print(f"  Val:   {len(val_paths):,}")
print(f"  Test:  {len(test_paths):,}")
print(f"  Формат: uint8, {IMG_SIZE[0]}×{IMG_SIZE[1]}")