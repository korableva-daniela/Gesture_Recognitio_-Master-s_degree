# test_model.py
"""
ФАЙЛ ДЛЯ ТЕСТИРОВАНИЯ ОБУЧЕННОЙ МОДЕЛИ РАСПОЗНАВАНИЯ ЖЕСТОВ
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (confusion_matrix, classification_report,
                             accuracy_score, precision_recall_fscore_support)
import os
import datetime

print("=" * 80)
print("ТЕСТИРОВАНИЕ МОДЕЛИ РАСПОЗНАВАНИЯ ЖЕСТОВ")
print("=" * 80)

# 1. ЗАГРУЗКА ДАННЫХ
print("\n1. Загрузка тестовых данных...")
X_test = np.load('gesture_dataset_structured/X_test.npy')
y_test = np.load('gesture_dataset_structured/y_test.npy')

print(f"   X_test shape: {X_test.shape}")
print(f"   y_test shape: {y_test.shape}")

# 2. ПРЕДОБРАБОТКА (ТОЧНО КАК ПРИ ОБУЧЕНИИ)
print("\n2. Предобработка данных...")
# Grayscale
X_test_processed = np.mean(X_test, axis=-1, keepdims=True).astype(np.float32)

# Нормализация (если данные в [0, 255])
if X_test_processed.max() > 1.0:
    X_test_processed = X_test_processed / 255.0

print(f"   После обработки: {X_test_processed.shape}")
print(f"   Диапазон: [{X_test_processed.min():.6f}, {X_test_processed.max():.6f}]")

# One-hot encoding
num_classes = 10
y_test_cat = keras.utils.to_categorical(y_test, num_classes)

# 3. ЗАГРУЗКА МОДЕЛИ
print("\n3. Загрузка обученной модели...")

# Поиск последней модели
models_dir = 'models'
model_files = [f for f in os.listdir(models_dir) if f.endswith('.keras')]
model_files.sort(key=lambda x: os.path.getmtime(os.path.join(models_dir, x)), reverse=True)

if model_files:
    latest_model = os.path.join(models_dir, model_files[1])
    print(f"   Найдена модель: {model_files[1]}")
    print(f"   Дата создания: {datetime.datetime.fromtimestamp(os.path.getmtime(latest_model))}")

    model = keras.models.load_model(latest_model)
    print("   ✓ Модель загружена успешно")

    # Информация о модели
    print(f"   Input shape: {model.input_shape}")
    print(f"   Output shape: {model.output_shape}")
else:
    print("   ⚠️ Модели не найдены в папке 'models'")
    print("   Завершение работы...")
    exit()

# 4. ТЕСТИРОВАНИЕ
print("\n4. Тестирование модели...")
print("   " + "-" * 50)

# Оценка метрик
test_loss, test_acc = model.evaluate(X_test_processed, y_test_cat, verbose=0)
print(f"   Test Accuracy:  {test_acc:.4f} ({test_acc * 100:.2f}%)")
print(f"   Test Loss:      {test_loss:.4f}")

# Предсказания
print("\n5. Генерация предсказаний...")
y_pred = model.predict(X_test_processed, verbose=0)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_test_cat, axis=1)

# 6. ПОДРОБНАЯ СТАТИСТИКА
print("\n6. Детальная статистика...")

# Accuracy по классам
class_accuracies = []
for class_idx in range(num_classes):
    mask = y_true == class_idx
    if np.sum(mask) > 0:
        class_acc = accuracy_score(y_true[mask], y_pred_classes[mask])
        class_accuracies.append(class_acc)
        print(f"   Класс {class_idx}: {class_acc:.4f} ({np.sum(mask)} samples)")

print(f"   Средняя accuracy по классам: {np.mean(class_accuracies):.4f}")

# Precision, Recall, F1
precision, recall, f1, support = precision_recall_fscore_support(
    y_true, y_pred_classes, average='weighted'
)

print(f"\n   Weighted Precision: {precision:.4f}")
print(f"   Weighted Recall:    {recall:.4f}")
print(f"   Weighted F1-Score:  {f1:.4f}")

# 7. MATRIX ОШИБОК
print("\n7. Построение матрицы ошибок...")

cm = confusion_matrix(y_true, y_pred_classes)

plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd',
            xticklabels=[f'Gesture {i}' for i in range(num_classes)],
            yticklabels=[f'Gesture {i}' for i in range(num_classes)],
            cbar_kws={'label': 'Количество образцов'})

plt.title(f'Confusion Matrix\nTest Accuracy: {test_acc:.4f} ({test_acc * 100:.2f}%)',
          fontsize=16, pad=20)
plt.ylabel('Истинный класс', fontsize=14)
plt.xlabel('Предсказанный класс', fontsize=14)
plt.tight_layout()

# Сохранение матрицы
os.makedirs('test_results', exist_ok=True)
matrix_path = f'test_results/confusion_matrix_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
plt.savefig(matrix_path, dpi=150, bbox_inches='tight')
print(f"   Матрица ошибок сохранена: {matrix_path}")
plt.show()

# 8. АНАЛИЗ ОШИБОК
print("\n8. Анализ ошибок классификации...")

# Находим наиболее частые ошибки
error_indices = np.where(y_pred_classes != y_true)[0]

if len(error_indices) > 0:
    print(f"   Общее количество ошибок: {len(error_indices)}/{len(y_true)}")
    print(f"   Процент ошибок: {len(error_indices) / len(y_true) * 100:.2f}%")

    # Анализ пар ошибочной классификации
    error_pairs = {}
    for idx in error_indices:
        true_class = y_true[idx]
        pred_class = y_pred_classes[idx]
        pair = (true_class, pred_class)
        error_pairs[pair] = error_pairs.get(pair, 0) + 1

    # Сортируем по частоте
    sorted_errors = sorted(error_pairs.items(), key=lambda x: x[1], reverse=True)

    print(f"\n   Топ-5 наиболее частых ошибок:")
    for (true_class, pred_class), count in sorted_errors[:5]:
        print(f"     {true_class} → {pred_class}: {count} ошибок "
              f"({count / len(error_indices) * 100:.1f}% от всех ошибок)")
else:
    print("   ✓ Идеальная классификация! Ошибок нет.")

# 9. ВИЗУАЛИЗАЦИЯ ОШИБОЧНЫХ ПРЕДСКАЗАНИЙ
print("\n9. Визуализация примеров с ошибками...")

if len(error_indices) > 0:
    # Выбираем до 10 примеров с ошибками
    num_examples_to_show = min(10, len(error_indices))
    sample_indices = error_indices[:num_examples_to_show]

    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.flatten()

    for i, idx in enumerate(sample_indices):
        if i < len(axes):
            # Отображение изображения
            img = X_test_processed[idx].squeeze()
            axes[i].imshow(img, cmap='gray')

            # Информация
            true_class = y_true[idx]
            pred_class = y_pred_classes[idx]
            confidence = np.max(y_pred[idx])

            axes[i].set_title(f"True: {true_class}\nPred: {pred_class}\nConf: {confidence:.2f}",
                              color='red', fontsize=10)
            axes[i].axis('off')

    # Скрываем пустые subplots
    for i in range(len(sample_indices), len(axes)):
        axes[i].axis('off')

    plt.suptitle(f'Примеры ошибочных предсказаний (первые {num_examples_to_show})', fontsize=14)
    plt.tight_layout()

    errors_path = f'test_results/error_examples_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
    plt.savefig(errors_path, dpi=150, bbox_inches='tight')
    print(f"   Примеры ошибок сохранены: {errors_path}")
    plt.show()
else:
    print("   Нет ошибок для визуализации")

# 10. ГИСТОГРАММА УВЕРЕННОСТИ
print("\n10. Анализ уверенности предсказаний...")

confidences = np.max(y_pred, axis=1)

plt.figure(figsize=(12, 5))

# Гистограмма уверенности для всех предсказаний
plt.subplot(1, 2, 1)
plt.hist(confidences, bins=30, alpha=0.7, color='blue', edgecolor='black')
plt.title('Распределение уверенности предсказаний')
plt.xlabel('Уверенность')
plt.ylabel('Количество')
plt.grid(True, alpha=0.3)

# Гистограмма уверенности для ошибочных предсказаний
plt.subplot(1, 2, 2)
if len(error_indices) > 0:
    error_confidences = confidences[error_indices]
    plt.hist(error_confidences, bins=20, alpha=0.7, color='red', edgecolor='black')
    plt.title('Уверенность для ошибочных предсказаний')
    plt.xlabel('Уверенность')
    plt.ylabel('Количество')
    avg_error_conf = np.mean(error_confidences)
    plt.axvline(x=avg_error_conf, color='darkred', linestyle='--',
                label=f'Среднее: {avg_error_conf:.3f}')
    plt.legend()
else:
    plt.text(0.5, 0.5, 'Нет ошибок', ha='center', va='center', fontsize=12)
    plt.title('Нет ошибочных предсказаний')

plt.grid(True, alpha=0.3)
plt.tight_layout()

confidence_path = f'test_results/confidence_distribution_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
plt.savefig(confidence_path, dpi=150, bbox_inches='tight')
print(f"   Гистограммы уверенности сохранены: {confidence_path}")
plt.show()

# 11. СОХРАНЕНИЕ ОТЧЕТА
print("\n11. Генерация детального отчета...")

report = classification_report(y_true, y_pred_classes,
                               target_names=[f'Gesture_{i}' for i in range(num_classes)],
                               output_dict=True)

# Сохранение отчета в файл
# 12. ИТОГОВЫЙ ВЫВОД
print("\n" + "=" * 80)
print("ИТОГОВЫЕ РЕЗУЛЬТАТЫ")
print("=" * 80)

if test_acc >= 0.95:
    print("\n🎉 ВЫДАЮЩИЙСЯ РЕЗУЛЬТАТ!")
    print(f"   Модель достигла {test_acc * 100:.2f}% точности на тесте.")
    print("   Готово для использования в реальных приложениях.")
elif test_acc >= 0.90:
    print("\n✓ ОТЛИЧНЫЙ РЕЗУЛЬТАТ!")
    print(f"   Модель показывает {test_acc * 100:.2f}% точности.")
    print("   Подходит для большинства практических задач.")
elif test_acc >= 0.80:
    print("\n✓ ХОРОШИЙ РЕЗУЛЬТАТ")
    print(f"   Точность {test_acc * 100:.2f}% приемлема для распознавания жестов.")
    print("   Можно улучшить с помощью аугментации данных.")
else:
    print("\n⚠️ ТРЕБУЕТСЯ УЛУЧШЕНИЕ")
    print(f"   Точность {test_acc * 100:.2f}% ниже ожидаемой.")
    print("   Рекомендуется дообучение с аугментацией.")

print(f"\n📊 Все результаты сохранены в папке: test_results/")
print("=" * 80)