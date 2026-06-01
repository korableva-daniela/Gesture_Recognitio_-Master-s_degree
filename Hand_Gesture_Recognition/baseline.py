
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
import os


print("=" * 70)
print(" НАУЧНЫЙ BASELINE АНАЛИЗ. АНАЛИЗ РАБОТЫ КЛАССИЧЕСКИХ АЛГОРИТМОВ МАШИННОГО ОБУЧЕНИЯ")
print("=" * 70)

# 1. ЗАГРУЗКА И АНАЛИЗ ДАННЫХ
print("\n ЭТАП 1: АНАЛИЗ ДАННЫХ")
X_train = np.load('gesture_dataset_structured/X_train.npy')
y_train = np.load('gesture_dataset_structured/y_train.npy')
X_test = np.load('gesture_dataset_structured/X_test.npy')
y_test = np.load('gesture_dataset_structured/y_test.npy')

print(f" Размеры данных:")
print(f"   X_train: {X_train.shape} → {X_train.shape[0]} изображений")
print(f"   X_test:  {X_test.shape}  → {X_test.shape[0]} изображений")
print(f"   Классы: {len(np.unique(y_train))} жестов")
print(f"   Разрешение: {X_train.shape[1]}×{X_train.shape[2]} пикселей")

# Статистика по классам
print(f"\n РАСПРЕДЕЛЕНИЕ КЛАССОВ:")
unique_train, counts_train = np.unique(y_train, return_counts=True)
unique_test, counts_test = np.unique(y_test, return_counts=True)

for cls in range(10):
    print(f"   Класс {cls}: {counts_train[cls]} train / {counts_test[cls]} test")

# 2. ПРЕДОБРАБОТКА С ИСПОЛЬЗОВАНИЕМ PCA
print("\n ЭТАП 2: ПРЕДОБРАБОТКА И УМЕНЬШЕНИЕ РАЗМЕРНОСТИ")
print("   Преобразование изображений в признаки...")

# Flatten изображений
X_train_flat = X_train.reshape(X_train.shape[0], -1)  # (4000, 49152)
X_test_flat = X_test.reshape(X_test.shape[0], -1)  # (1000, 49152)

print(f"   Исходная размерность: {X_train_flat.shape[1]} признаков")

# Применение PCA для сохранения 95% дисперсии
pca = PCA(n_components=0.95, random_state=42, svd_solver='full')
X_train_pca = pca.fit_transform(X_train_flat)
X_test_pca = pca.transform(X_test_flat)

print(f"   После PCA: {X_train_pca.shape[1]} признаков")
print(f"   Объясненная дисперсия: {np.sum(pca.explained_variance_ratio_):.3f}")

# 3. ОБУЧЕНИЕ МОДЕЛЕЙ С КРОСС-ВАЛИДАЦИЕЙ
print("\n ЭТАП 3: ОБУЧЕНИЕ И СРАВНЕНИЕ МОДЕЛЕЙ")
print("   Тестируем 4 классических алгоритма...")

models = {
    'Random Forest': RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        random_state=42,
        n_jobs=-1
    ),
    'SVM (RBF ядро)': SVC(
        kernel='rbf',
        C=1.0,
        gamma='scale',
        random_state=42
    ),
    'k-Nearest Neighbors': KNeighborsClassifier(
        n_neighbors=5,
        weights='distance',
        metric='minkowski'
    ),
    'Decision Tree': DecisionTreeClassifier(
        max_depth=15,
        random_state=42
    )
}

results = {}
detailed_results = {}

for name, model in models.items():
    print(f"\n   Модель: {name}")
    print(f"   {'─' * 30}")

    # Обучение
    model.fit(X_train_pca, y_train)

    # Предсказание
    y_pred = model.predict(X_test_pca)

    # Метрики
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average='weighted'
    )

    results[name] = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1)
    }

    print(f"   Accuracy:  {accuracy:.4f}")
    print(f"   Precision: {precision:.4f}")
    print(f"   Recall:    {recall:.4f}")
    print(f"   F1-Score:  {f1:.4f}")

# 4. ВЫБОР ЛУЧШЕЙ МОДЕЛИ И ДЕТАЛЬНЫЙ АНАЛИЗ
print("\n ЭТАП 4: АНАЛИЗ РЕЗУЛЬТАТОВ")
best_model_name = max(results, key=lambda x: results[x]['accuracy'])
best_accuracy = results[best_model_name]['accuracy']

print(f"   Лучшая модель: {best_model_name}")
print(f"   Точность: {best_accuracy:.4f} ({best_accuracy * 100:.2f}%)")

# Обучение лучшей модели для детального анализа
best_model = models[best_model_name]
best_model.fit(X_train_pca, y_train)
y_pred_best = best_model.predict(X_test_pca)

# 5. ВИЗУАЛИЗАЦИЯ
print("\n ЭТАП 5: СОЗДАНИЕ НАУЧНЫХ ВИЗУАЛИЗАЦИЙ")
os.makedirs('results/figures', exist_ok=True)

# 5.1 Confusion Matrix лучшей модели
plt.figure(figsize=(14, 12))
cm = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm, annot=True,  annot_kws={"size": 14, "weight": "bold"}, fmt='d', cmap='YlOrRd',
            xticklabels=[f'Gesture {i}' for i in range(10)],
            yticklabels=[f'Gesture {i}' for i in range(10)])
plt.title(f'Confusion Matrix - {best_model_name}\nAccuracy: {best_accuracy:.4f}',
          fontsize=22, pad=20)
plt.ylabel('True Label', fontsize=16)
plt.xlabel('Predicted Label', fontsize=16)
plt.tight_layout()
plt.savefig('results/figures/confusion_matrix_baseline.png',
            dpi=300, bbox_inches='tight')
plt.show()

# 5.2 Сравнение моделей
plt.figure(figsize=(12, 8))
model_names = list(results.keys())
accuracies = [results[m]['accuracy'] for m in model_names]
f1_scores = [results[m]['f1_score'] for m in model_names]

x = np.arange(len(model_names))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 8))
rects1 = ax.bar(x - width / 2, accuracies, width, label='Accuracy',
                color='steelblue', alpha=0.8)
rects2 = ax.bar(x + width / 2, f1_scores, width, label='F1-Score',
                color='lightcoral', alpha=0.8)

ax.set_xlabel('Model', fontsize=14)
ax.set_ylabel('Score', fontsize=14)
ax.set_title('Comparison of Baseline Models', fontsize=16, pad=20)
ax.set_xticks(x)
ax.set_xticklabels(model_names, rotation=15)
ax.set_ylim([0, 1.0])
ax.legend()
ax.grid(True, alpha=0.3, axis='y')


# Добавление значений на столбцы
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom',
                    fontsize=10)


autolabel(rects1)
autolabel(rects2)

plt.tight_layout()
plt.savefig('results/figures/model_comparison_baseline.png',
            dpi=300, bbox_inches='tight')
plt.show()

# 5.3 Анализ ошибок по классам
print("\n АНАЛИЗ ОШИБОК ПО КЛАССАМ:")
class_report = classification_report(y_test, y_pred_best, output_dict=True)

plt.figure(figsize=(14, 8))
classes = [f'Class {i}' for i in range(10)]
precision_vals = [class_report[str(i)]['precision'] for i in range(10)]
recall_vals = [class_report[str(i)]['recall'] for i in range(10)]

x = np.arange(len(classes))
width = 0.35

fig, ax = plt.subplots(figsize=(14, 8))
rects1 = ax.bar(x - width / 2, precision_vals, width, label='Precision',
                color='mediumseagreen', alpha=0.8)
rects2 = ax.bar(x + width / 2, recall_vals, width, label='Recall',
                color='goldenrod', alpha=0.8)

ax.set_xlabel('Gesture Class', fontsize=14)
ax.set_ylabel('Score', fontsize=14)
ax.set_title(f'Precision and Recall by Class - {best_model_name}',
             fontsize=16, pad=20)
ax.set_xticks(x)
ax.set_xticklabels(classes)
ax.set_ylim([0, 1.1])
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('results/figures/class_performance_baseline.png',
            dpi=300, bbox_inches='tight')
plt.show()
# 5.4 Детальный анализ ошибок для лучшей модели
print("\n ЭТАП 6: ДЕТАЛЬНЫЙ АНАЛИЗ ОШИБОК КЛАССИФИКАЦИИ")

# Для лучшей модели (SVM или другая)
y_pred = best_model.predict(X_test_pca)
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=[f'Gesture {i}' for i in range(10)],
            yticklabels=[f'Gesture {i}' for i in range(10)])
plt.title(f'Confusion Matrix - {best_model_name} (Accuracy: {best_accuracy:.3f})',
          fontsize=16, pad=20)
plt.ylabel('True Label', fontsize=14)
plt.xlabel('Predicted Label', fontsize=14)
plt.tight_layout()
plt.savefig('results/figures/detailed_confusion_matrix.png',
            dpi=300, bbox_inches='tight')
plt.show()

# Анализ: какие жесты чаще всего путаются
print("\n АНАЛИЗ ПЕРЕПУТЫВАНИЯ ЖЕСТОВ:")
print(" ТОП-3 пары жестов, которые чаще всего путаются:")

# Находим пары с наибольшим количеством ошибок (исключая диагональ)
error_pairs = []
for i in range(10):
    for j in range(10):
        if i != j and cm[i, j] > 0:
            error_pairs.append((i, j, cm[i, j]))

# Сортируем по количеству ошибок
error_pairs.sort(key=lambda x: x[2], reverse=True)

# Выводим топ-3
for idx, (true_class, pred_class, count) in enumerate(error_pairs[:3], 1):
    print(f"   {idx}. True: Gesture {true_class} → Predicted: Gesture {pred_class}")
    print(f"      Количество ошибок: {count} образцов")
    print(f"      Процент от класса {true_class}: {count/counts_test[true_class]*100:.1f}%")

# Анализ матрицы ошибок по строкам (какие классы хуже распознаются)
print("\n АНАЛИЗ СЛОЖНЫХ ДЛЯ КЛАССИФИКАЦИИ КЛАССОВ:")
for class_idx in range(10):
    total_samples = counts_test[class_idx]
    correct = cm[class_idx, class_idx]
    errors = total_samples - correct
    if errors > 0:
        error_rate = errors / total_samples * 100
        # Находим наиболее частую ошибку для этого класса
        pred_errors = [(j, cm[class_idx, j]) for j in range(10) if j != class_idx]
        if pred_errors:
            most_common_error = max(pred_errors, key=lambda x: x[1])
            print(f"   Класс {class_idx}: {correct}/{total_samples} верно")
            print(f"      Чаще всего путают с классом {most_common_error[0]} "
                  f"({most_common_error[1]} раз, {most_common_error[1]/errors*100:.1f}% ошибок)")





