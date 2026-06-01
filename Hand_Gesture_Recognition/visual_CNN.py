import numpy as np
from tensorflow import keras
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import os
import datetime
import visualkeras
from tensorflow.keras.utils import plot_model

print("CNN для распознавания жестов рук")
print("=" * 80)

# 1. Загрузка выборок
X_train = np.load('gesture_dataset_structured/X_train.npy')  # Люди 00-05
X_val = np.load('gesture_dataset_structured/X_val.npy')  # Люди 06-07
X_test = np.load('gesture_dataset_structured/X_test.npy')  # Люди 08-09

y_train = np.load('gesture_dataset_structured/y_train.npy')
y_val = np.load('gesture_dataset_structured/y_val.npy')
y_test = np.load('gesture_dataset_structured/y_test.npy')

persons_train = np.load('gesture_dataset_structured/persons_train.npy')
persons_val = np.load('gesture_dataset_structured/persons_val.npy')
persons_test = np.load('gesture_dataset_structured/persons_test.npy')

print(f"Загружено:")
print(f"  X_train: {X_train.shape} (люди: {np.unique(persons_train)})")
print(f"  X_val:   {X_val.shape}   (люди: {np.unique(persons_val)})")
print(f"  X_test:  {X_test.shape}  (люди: {np.unique(persons_test)})")
print(f"  y_train: {y_train.shape}, y_val: {y_val.shape}, y_test: {y_test.shape}")

# 2. Проверка пересечений
print(f"\nПроверка:")
train_people = set(persons_train)
val_people = set(persons_val)
test_people = set(persons_test)

print(f"  Train люди: {train_people}")
print(f"  Val люди:   {val_people}")
print(f"  Test люди:  {test_people}")
print(f"  Пересечения train-val:   {train_people.intersection(val_people)}")
print(f"  Пересечения train-test:  {train_people.intersection(test_people)}")
print(f"  Пересечения val-test:    {val_people.intersection(test_people)}")

if (train_people.intersection(val_people) or
        train_people.intersection(test_people) or
        val_people.intersection(test_people)):
    print(" ВНИМАНИЕ: Есть пересечения! ")
else:
    print("  Разделение корректно!")

# 3. Проверка диапазона данных
print(f"\nДиапазон данных:")
print(f"  X_train: [{X_train.min():.3f}, {X_train.max():.3f}]")
print(f"  X_val:   [{X_val.min():.3f}, {X_val.max():.3f}]")
print(f"  X_test:  [{X_test.min():.3f}, {X_test.max():.3f}]")

# 4. Преобразование в grayscale
print(f"\nПреобразование в grayscale...")
X_train_gray = np.mean(X_train, axis=-1, keepdims=True).astype(np.float32)
X_val_gray = np.mean(X_val, axis=-1, keepdims=True).astype(np.float32)
X_test_gray = np.mean(X_test, axis=-1, keepdims=True).astype(np.float32)

print(f"  После grayscale:")
print(f"  X_train: [{X_train_gray.min():.6f}, {X_train_gray.max():.6f}]")
print(f"  X_val:   [{X_val_gray.min():.6f}, {X_val_gray.max():.6f}]")
print(f"  X_test:  [{X_test_gray.min():.6f}, {X_test_gray.max():.6f}]")

# 5. One-hot encoding
num_classes = 10
y_train_cat = keras.utils.to_categorical(y_train, num_classes)
y_val_cat = keras.utils.to_categorical(y_val, num_classes)
y_test_cat = keras.utils.to_categorical(y_test, num_classes)

print(f"\nРазмеры выборок (после subject-wise split):")
print(f"  Train: {X_train_gray.shape[0]:,} изображений")
print(f"  Val:   {X_val_gray.shape[0]:,} изображений")
print(f"  Test:  {X_test_gray.shape[0]:,} изображений")


# 6. Создание модели
def create_model(input_shape, num_classes):
    model = models.Sequential([
        layers.Input(shape=input_shape, name='input'),

        # Блок 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', name='conv1'),
        layers.BatchNormalization(name='bn1'),
        layers.MaxPooling2D((2, 2), name='pool1'),
        layers.Dropout(0.3, name='dropout1'),

        # Блок 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv2'),
        layers.BatchNormalization(name='bn2'),
        layers.MaxPooling2D((2, 2), name='pool2'),
        layers.Dropout(0.4, name='dropout2'),

        # Блок 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same', name='conv3'),
        layers.BatchNormalization(name='bn3'),
        layers.MaxPooling2D((2, 2), name='pool3'),
        layers.Dropout(0.5, name='dropout3'),

        # Глобальный пулинг
        layers.GlobalAveragePooling2D(name='global_avg_pool'),

        # Полносвязный слой
        layers.Dense(128, activation='relu',
                     kernel_regularizer=keras.regularizers.l2(0.001),
                     name='dense1'),
        layers.BatchNormalization(name='bn4'),
        layers.Dropout(0.6, name='dropout4'),

        # Выходной слой
        layers.Dense(num_classes, activation='softmax', name='output')
    ])

    return model


model = create_model(X_train_gray.shape[1:], num_classes)

# Компиляция с gradient clipping для стабильности
model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=0.0003,
        clipnorm=1.0
    ),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\nАрхитектура модели:")
model.summary()

# ===================== ВИЗУАЛИЗАЦИЯ МОДЕЛИ =====================
print("\n" + "=" * 60)
print("ВИЗУАЛИЗАЦИЯ АРХИТЕКТУРЫ НЕЙРОННОЙ СЕТИ")
print("=" * 60)

# Создаем директорию для визуализаций
os.makedirs('visualizations', exist_ok=True)
visualization_time = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')

# 1. Стандартная визуализация Keras (график)
print("\n1. Создание стандартной визуализации архитектуры...")
plot_model_path = f'visualizations/model_architecture_{visualization_time}.png'
try:
    plot_model(
        model,
        to_file=plot_model_path,
        show_shapes=True,
        show_layer_names=True,
        show_layer_activations=True,
        show_dtype=False,
        show_trainable=False,
        rankdir='TB',  # TB - вертикально, LR - горизонтально
        expand_nested=False,
        dpi=150
    )
    print(f"✓ График архитектуры сохранен: {plot_model_path}")
except Exception as e:
    print(f"✗ Ошибка при создании стандартной визуализации: {e}")

# 2. Красивая визуализация с VisualKeras
print("\n2. Создание цветной визуализации с VisualKeras...")
try:
    # Настройка цветов для разных типов слоев
    from collections import defaultdict

    color_map = defaultdict(lambda: 'gray')
    color_map[layers.Conv2D] = 'orange'
    color_map[layers.Dense] = 'green'
    color_map[layers.Dropout] = 'red'
    color_map[layers.BatchNormalization] = 'blue'
    color_map[layers.MaxPooling2D] = 'purple'
    color_map[layers.GlobalAveragePooling2D] = 'brown'
    color_map[layers.InputLayer] = 'lightgray'

    # Создаем визуализацию
    visualkeras_path = f'visualizations/visualkeras_model_{visualization_time}.png'
    visualkeras.layered_view(
        model,
        legend=True,
        to_file=visualkeras_path,
        type_ignore=[],
        scale_xy=15,
        scale_z=1,
        one_dim_orientation='x',
        color_map=color_map,
        background_fill='white',
        padding=20,
        spacing=20
    )
    print(f"✓ Цветная визуализация сохранена: {visualkeras_path}")

except Exception as e:
    print(f"✗ Ошибка при создании цветной визуализации: {e}")

# 3. Текстовая схема архитектуры (исправленная)
print("\n3. Текстовая схема архитектуры:")
print("-" * 50)
print("CNN для распознавания жестов рук")
print("-" * 50)
print(f"Вход: изображение в градациях серого")
print(f"Размер входа: {X_train_gray.shape[1:]}")
print(f"Количество классов: {num_classes}")

# Используем summary для получения информации
print("\nДетальная информация о слоях:")
print("-" * 50)

# Более простой и надежный способ
config = model.get_config()
print(f"\nКонфигурация модели:")
print(f"Количество слоев: {len(config['layers'])}")

# Проходим по слоям и показываем информацию
for i, layer in enumerate(model.layers):
    layer_type = layer.__class__.__name__
    layer_name = layer.name
    params = layer.count_params()

    print(f"\n[{i + 1}] {layer_name} ({layer_type})")
    print(f"    Параметры: {params:,}")

    # Показываем специфическую информацию для каждого типа слоя
    if hasattr(layer, 'filters'):
        print(f"    Фильтры: {layer.filters}")
    if hasattr(layer, 'kernel_size'):
        print(f"    Размер ядра: {layer.kernel_size}")
    if hasattr(layer, 'pool_size'):
        print(f"    Размер пула: {layer.pool_size}")
    if hasattr(layer, 'units'):
        print(f"    Нейроны: {layer.units}")
    if hasattr(layer, 'activation'):
        activation_name = layer.activation.__name__ if hasattr(layer.activation, '__name__') else str(layer.activation)
        print(f"    Активация: {activation_name}")
    if hasattr(layer, 'rate'):
        print(f"    Rate: {layer.rate}")

print("\n" + "-" * 50)
print(f"Всего параметров: {model.count_params():,}")

# 4. Визуализация размеров тензоров через модель
print("\n4. Поток данных через модель:")
print(f"Входные данные: {X_train_gray.shape[1:]}")
print(f"Тип: Градации серого (1 канал)")

# Создаем временную модель для просмотра промежуточных выходов
print("\nРазмеры после каждого слоя:")
try:
    # Создаем модель, которая возвращает выходы всех слоев
    layer_outputs = [layer.output for layer in model.layers]
    activation_model = models.Model(inputs=model.input, outputs=layer_outputs)

    # Берем один пример для предсказания
    sample_input = X_train_gray[0:1]
    activations = activation_model.predict(sample_input, verbose=0)

    for i, (layer, activation) in enumerate(zip(model.layers, activations)):
        layer_name = layer.name
        layer_type = layer.__class__.__name__

        if i == 0:
            print(f"\nСлой {i + 1}: {layer_name} ({layer_type})")
            print(f"  Вход: {sample_input.shape[1:]}")
            print(f"  Выход: {activation.shape[1:]}")
        else:
            print(f"\nСлой {i + 1}: {layer_name} ({layer_type})")
            print(f"  Выход: {activation.shape[1:]}")

except Exception as e:
    print(f"Не удалось получить промежуточные выходы: {e}")
    # Альтернативный способ - использовать summary
    print("\nИспользуем summary модели для размеров:")
    # Создаем строковый буфер для summary
    import io

    string_buffer = io.StringIO()
    model.summary(print_fn=lambda x: string_buffer.write(x + '\n'))
    summary_str = string_buffer.getvalue()
    lines = summary_str.split('\n')

    # Показываем только строки с информацией о слоях
    for line in lines:
        if 'conv' in line.lower() or 'dense' in line.lower() or 'pool' in line.lower() or 'dropout' in line.lower() or 'batch' in line.lower():
            print(line)

print("\n" + "-" * 50)

# 5. Создание HTML отчета с визуализацией
print("\n5. Создание HTML отчета...")
try:
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Визуализация CNN для распознавания жестов рук</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; }}
            .container {{ max-width: 1200px; margin: 0 auto; }}
            h1 {{ color: #333; border-bottom: 2px solid #4CAF50; padding-bottom: 10px; }}
            .section {{ margin: 30px 0; padding: 20px; background: #f9f9f9; border-radius: 10px; }}
            .image-container {{ text-align: center; margin: 20px 0; }}
            .image-container img {{ max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 5px; }}
            .stats {{ background: #e8f5e8; padding: 15px; border-radius: 5px; margin: 10px 0; }}
            .layer-info {{ background: white; padding: 10px; margin: 5px 0; border-left: 4px solid #4CAF50; }}
            .success {{ color: green; }}
            .error {{ color: red; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>CNN для распознавания жестов рук</h1>

            <div class="section">
                <h2>Информация о модели</h2>
                <div class="stats">
                    <p><strong>Дата создания:</strong> {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                    <p><strong>Всего параметров:</strong> {model.count_params():,}</p>
                    <p><strong>Количество слоев:</strong> {len(model.layers)}</p>
                    <p><strong>Входной размер:</strong> {X_train_gray.shape[1:]}</p>
                    <p><strong>Количество классов:</strong> {num_classes}</p>
                </div>
            </div>

            <div class="section">
                <h2>Архитектура модели</h2>
                <div class="image-container">
                    <img src="model_architecture_{visualization_time}.png" alt="Архитектура CNN">
                    <p>Рис. 1: Графическое представление архитектуры нейронной сети</p>
                </div>
            </div>

            <div class="section">
                <h2>Цветная визуализация</h2>
                <div class="image-container">
                    <img src="visualkeras_model_{visualization_time}.png" alt="Цветная визуализация">
                    <p>Рис. 2: Цветная визуализация с использованием VisualKeras</p>
                </div>
            </div>

            <div class="section">
                <h2>Структура модели</h2>
                <pre style="background: #f5f5f5; padding: 15px; border-radius: 5px; overflow-x: auto;">
"""

    # Добавляем summary модели
    import io

    string_buffer = io.StringIO()
    model.summary(print_fn=lambda x: string_buffer.write(x + '\n'))
    summary_str = string_buffer.getvalue()
    html_content += summary_str.replace('<', '&lt;').replace('>', '&gt;')

    html_content += """
                </pre>
            </div>
        </div>
    </body>
    </html>
    """

    html_path = f'visualizations/model_report_{visualization_time}.html'
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

    print(f"✓ HTML отчет сохранен: {html_path}")
    print(f"  Откройте файл в браузере для просмотра.")

except Exception as e:
    print(f"✗ Ошибка при создании HTML отчета: {e}")

print("\n" + "=" * 60)
print("ВИЗУАЛИЗАЦИЯ ЗАВЕРШЕНА")
print("=" * 60)

# 7. Callbacks
current_time = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
os.makedirs('models', exist_ok=True)

callbacks = [
    keras.callbacks.ModelCheckpoint(
        filepath=f'models/best_model_{current_time}.keras',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    ),
    keras.callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=12,
        min_delta=0.001,
        restore_best_weights=True,
        verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=4,
        min_lr=0.00001,
        verbose=1
    )
]

# 8. Обучение
print("\n" + "=" * 60)
print("Начало обучения (subject-wise split)")
print("=" * 60)

history = model.fit(
    X_train_gray, y_train_cat,  # Обучающая выборка (00-05)
    validation_data=(X_val_gray, y_val_cat),  # Валидационная (06-07)
    epochs=40,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

# 9. Оценка
print("\n" + "=" * 60)
print("Результаты обучения (subject-wise split)")
print("=" * 60)

# Загружаем лучшую модель
best_model = keras.models.load_model(f'models/best_model_{current_time}.keras')

# Оценка на тестовой выборке (новые люди)
test_loss, test_acc = best_model.evaluate(X_test_gray, y_test_cat, verbose=0)

best_val_acc = max(history.history['val_accuracy'])
final_train_acc = history.history['accuracy'][-1]
final_val_acc = history.history['val_accuracy'][-1]

print(f"Лучшая val accuracy: {best_val_acc:.4f} ({best_val_acc * 100:.1f}%)")
print(f"Финальная train accuracy: {final_train_acc:.4f} ({final_train_acc * 100:.1f}%)")
print(f"Финальная val accuracy:   {final_val_acc:.4f} ({final_val_acc * 100:.1f}%)")
print(f"Test accuracy (новые люди): {test_acc:.4f} ({test_acc * 100:.1f}%)")

# Разрыв между train и val (показатель переобучения)
train_val_gap = final_train_acc - final_val_acc
print(f"Разрыв train-val: {train_val_gap:.4f} ({' Норма' if train_val_gap < 0.1 else ' Возможно переобучение'})")

# 10. Графики
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Accuracy
axes[0, 0].plot(history.history['accuracy'], label='Train', linewidth=2, color='blue')
axes[0, 0].plot(history.history['val_accuracy'], label='Val', linewidth=2, color='orange')
axes[0, 0].set_title('Точность (Accuracy)', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Эпоха', fontsize=12)
axes[0, 0].set_ylabel('Accuracy', fontsize=12)
axes[0, 0].legend(loc='lower right')
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].set_ylim([0, 1.05])
axes[0, 0].fill_between(range(len(history.history['accuracy'])),
                        history.history['accuracy'],
                        history.history['val_accuracy'],
                        alpha=0.1, color='gray')

# 2. Loss
axes[0, 1].plot(history.history['loss'], label='Train', linewidth=2, color='red')
axes[0, 1].plot(history.history['val_loss'], label='Val', linewidth=2, color='green')
axes[0, 1].set_title('Потери (Loss)', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Эпоха', fontsize=12)
axes[0, 1].set_ylabel('Loss', fontsize=12)
axes[0, 1].legend(loc='upper right')
axes[0, 1].grid(True, alpha=0.3)

# 3. Learning Rate History (если доступно)
if 'lr' in history.history:
    axes[1, 0].plot(history.history['lr'], linewidth=2, color='purple')
    axes[1, 0].set_title('Динамика Learning Rate', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Эпоха', fontsize=12)
    axes[1, 0].set_ylabel('Learning Rate', fontsize=12)
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_yscale('log')
else:
    # График разницы между train и val loss
    loss_gap = [history.history['loss'][i] - history.history['val_loss'][i]
                for i in range(len(history.history['loss']))]
    axes[1, 0].plot(loss_gap, linewidth=2, color='brown')
    axes[1, 0].axhline(y=0, color='black', linestyle='-', alpha=0.3)
    axes[1, 0].set_title('Разница Train-Val Loss', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Эпоха', fontsize=12)
    axes[1, 0].set_ylabel('Loss Gap', fontsize=12)
    axes[1, 0].grid(True, alpha=0.3)

# 4. Разрыв между train и val accuracy
accuracy_gap = [history.history['accuracy'][i] - history.history['val_accuracy'][i]
                for i in range(len(history.history['accuracy']))]

axes[1, 1].plot(accuracy_gap, linewidth=2, color='darkviolet')
axes[1, 1].axhline(y=0.1, color='red', linestyle='--', alpha=0.7,
                   label='Критический порог (10%)')
axes[1, 1].axhline(y=0.05, color='orange', linestyle='--', alpha=0.7,
                   label='Нормальный порог (5%)')
axes[1, 1].axhline(y=0.02, color='green', linestyle='--', alpha=0.7,
                   label='Отличный результат (2%)')
axes[1, 1].fill_between(range(len(accuracy_gap)), 0, accuracy_gap,
                        alpha=0.2, color='purple')
axes[1, 1].set_title(f'Разрыв Train-Val Accuracy\nФинальный: {accuracy_gap[-1] * 100:.2f}%',
                     fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('Эпоха', fontsize=12)
axes[1, 1].set_ylabel('Разница (Train - Val)', fontsize=12)
axes[1, 1].legend(loc='upper right')
axes[1, 1].grid(True, alpha=0.3)

# Общий заголовок
plt.suptitle(f'Результаты обучения CNN для распознавания жестов рук\n'
             f'Subject-wise Split | Test Accuracy (люди 08,09): {test_acc * 100:.1f}%\n'
             f'Лучшая Val Accuracy: {best_val_acc * 100:.1f}% | Разрыв Train-Val: {train_val_gap * 100:.1f}%',
             fontsize=16, fontweight='bold', y=1.02)

plt.tight_layout()
plt.savefig(f'models/training_history_detailed_{current_time}.png', dpi=150, bbox_inches='tight')
plt.show()

# 11. Сохранение
final_model_path = f'models/final_model_{current_time}.keras'
best_model.save(final_model_path)

print("\n" + "=" * 80)
print(f"Модель сохранена: {final_model_path}")
print("=" * 80)
print(f"\nДополнительно созданы визуализации в папке 'visualizations':")
print(f"  1. model_architecture_{visualization_time}.png - график архитектуры")
print(f"  2. visualkeras_model_{visualization_time}.png - цветная визуализация")
print(f"  3. model_report_{visualization_time}.html - HTML отчет")
print("=" * 80)