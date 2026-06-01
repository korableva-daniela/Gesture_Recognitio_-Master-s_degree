"""
Визуализация датасета Hagrid: примеры жестов и распределение классов
Автор: магистерская диссертация
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

# Настройки
DATASET_PATH = 'data/hagrid-classification-512p'
NUM_EXAMPLES = 18  # по одному примеру на каждый жест

# Цветовая карта для диаграммы
COLORS = plt.cm.Set3(np.linspace(0, 1, 20))

print("=" * 70)
print(" ВИЗУАЛИЗАЦИЯ ДАТАСЕТА HAGRID")
print("=" * 70)

# ============================================================
# 1. ПОЛУЧАЕМ СПИСОК ВСЕХ КЛАССОВ
# ============================================================

if not os.path.exists(DATASET_PATH):
    print(f"Ошибка: папка {DATASET_PATH} не найдена")
    exit(1)

# Получаем все папки (классы жестов)
classes = [d for d in os.listdir(DATASET_PATH)
           if os.path.isdir(os.path.join(DATASET_PATH, d))]
classes.sort()

print(f"\nНайдено классов: {len(classes)}")
print("Список жестов:", ", ".join(classes))

# ============================================================
# 2. ПОДСЧИТЫВАЕМ КОЛИЧЕСТВО ИЗОБРАЖЕНИЙ В КАЖДОМ КЛАССЕ
# ============================================================

print("\nПодсчет изображений...")

class_counts = {}
total_images = 0

for class_name in classes:
    class_dir = os.path.join(DATASET_PATH, class_name)
    # Считаем файлы изображений (jpg, jpeg, png)
    images = [f for f in os.listdir(class_dir)
              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    count = len(images)
    class_counts[class_name] = count
    total_images += count
    print(f"  {class_name}: {count:,} шт.")

print(f"\nВсего изображений: {total_images:,}")

# ============================================================
# 3. ВЫБИРАЕМ ПРИМЕРЫ ДЛЯ КАЖДОГО ЖЕСТА
# ============================================================

print("\nПоиск примеров изображений...")

example_images = []
example_labels = []

for class_name in classes:
    class_dir = os.path.join(DATASET_PATH, class_name)
    # Берем первое попавшееся изображение
    images = [f for f in os.listdir(class_dir)
              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    if images:
        # Берем центральное изображение (не первое, не последнее)
        mid_idx = len(images) // 2
        img_path = os.path.join(class_dir, images[mid_idx])

        # Загружаем изображение
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (128, 128))
            example_images.append(img)
            # Форматируем название: убираем длинные префиксы при необходимости
            display_name = class_name
            if len(display_name) > 15:
                display_name = display_name[:12] + "..."
            example_labels.append(display_name)

print(f"Загружено примеров: {len(example_images)}")

# ============================================================
# 4. СТРОИМ ГАЛЕРЕЮ ЖЕСТОВ
# ============================================================

print("\nПостроение галереи жестов...")

# Определяем размер сетки
n_classes = len(example_images)
n_cols = 6
n_rows = (n_classes + n_cols - 1) // n_cols

fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 3 * n_rows))
fig.suptitle('Примеры жестов из датасета Hagrid', fontsize=18, fontweight='bold', y=1.02)

# Если axes одномерный при n_rows=1, делаем его двумерным
if n_rows == 1:
    axes = axes.reshape(1, -1)

for i, (img, label) in enumerate(zip(example_images, example_labels)):
    row = i // n_cols
    col = i % n_cols
    axes[row, col].imshow(img)
    axes[row, col].set_title(label, fontsize=15, fontweight='bold')
    axes[row, col].axis('off')

# Скрываем пустые подграфики
for i in range(len(example_images), n_rows * n_cols):
    row = i // n_cols
    col = i % n_cols
    axes[row, col].axis('off')

plt.tight_layout()
plt.savefig('hagrid_gallery.png', dpi=150, bbox_inches='tight')
plt.show()
print("  Сохранено: hagrid_gallery.png")

# ============================================================
# 5. СТРОИМ ДИАГРАММУ РАСПРЕДЕЛЕНИЯ КЛАССОВ
# ============================================================

print("\nПостроение диаграммы распределения...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# 5.1. Столбчатая диаграмма
classes_names = list(class_counts.keys())
counts = list(class_counts.values())

# Сортируем по убыванию для наглядности
sorted_indices = np.argsort(counts)[::-1]
classes_sorted = [classes_names[i] for i in sorted_indices]
counts_sorted = [counts[i] for i in sorted_indices]

# Короткие названия для подписей
short_names = [c if len(c) <= 12 else c[:10] + '..' for c in classes_sorted]

bars = ax1.bar(range(len(classes_sorted)), counts_sorted, color=COLORS[:len(classes_sorted)])
ax1.set_xlabel('Жесты', fontsize=12)
ax1.set_ylabel('Количество изображений', fontsize=12)
ax1.set_title('Распределение изображений по классам', fontsize=14, fontweight='bold')
ax1.set_xticks(range(len(classes_sorted)))
ax1.set_xticklabels(short_names, rotation=45, ha='right', fontsize=9)

# Добавляем значения на столбцы
for bar, count in zip(bars, counts_sorted):
    ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 100,
             f'{count:,}', ha='center', va='bottom', fontsize=8)

# 5.2. Круговая диаграмма (топ-5 + остальные)
if len(classes_sorted) > 5:
    top5 = classes_sorted[:5]
    top5_counts = counts_sorted[:5]
    other_count = sum(counts_sorted[5:])

    pie_labels = top5 + ['остальные']
    pie_counts = top5_counts + [other_count]
else:
    pie_labels = classes_sorted
    pie_counts = counts_sorted

# Строим круговую диаграмму
wedges, texts, autotexts = ax2.pie(pie_counts, labels=pie_labels, autopct='%1.1f%%',
                                   colors=COLORS[:len(pie_labels)], startangle=90)
ax2.set_title('Распределение классов (круговая диаграмма)', fontsize=14, fontweight='bold')

# Настраиваем подписи
for text in texts:
    text.set_fontsize(9)
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
    autotext.set_fontsize(9)

plt.tight_layout()
plt.savefig('hagrid_class_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
print("  Сохранено: hagrid_class_distribution.png")

# ============================================================
# 6. ВЫВОДИМ СТАТИСТИКУ В КОНСОЛЬ
# ============================================================

print("\n" + "=" * 70)
print("СТАТИСТИКА ДАТАСЕТА")
print("=" * 70)
print(f"Всего жестов: {len(classes)}")
print(f"Всего изображений: {total_images:,}")
print(f"Среднее на класс: {total_images / len(classes):.0f}")
print(f"Минимум: {min(class_counts.values()):,} ({min(class_counts, key=class_counts.get)})")
print(f"Максимум: {max(class_counts.values()):,} ({max(class_counts, key=class_counts.get)})")

# Проверка на дисбаланс
min_count = min(class_counts.values())
max_count = max(class_counts.values())
ratio = max_count / min_count
print(f"Соотношение max/min: {ratio:.2f}")
if ratio > 2:
    print("  ⚠️  Классы несбалансированы")
else:
    print("  ✓ Классы хорошо сбалансированы")

print("\n" + "=" * 70)
print("ГОТОВО!")
print("=" * 70)
print("\nСозданные файлы:")
print("  - hagrid_gallery.png (примеры жестов)")
print("  - hagrid_class_distribution.png (диаграммы распределения)")