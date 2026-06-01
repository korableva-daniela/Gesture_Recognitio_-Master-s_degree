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
        layers.Input(shape=input_shape),

        # Блок 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Блок 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),

        # Блок 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.5),

        # Глобальный пулинг
        layers.GlobalAveragePooling2D(),

        # Полносвязный слой
        layers.Dense(128, activation='relu',
                     kernel_regularizer=keras.regularizers.l2(0.001)),  # L2 регуляризация
        layers.BatchNormalization(),
        layers.Dropout(0.6),
        # Выходной слой
        layers.Dense(num_classes, activation='softmax')
    ])

    return model


model = create_model(X_train_gray.shape[1:], num_classes)
import visualkeras
from PIL import ImageFont, ImageDraw, Image
import numpy as np

# Создаем цветовую карту для слоев
color_map = {
    layers.Conv2D: 'skyblue',
    layers.MaxPooling2D: 'lightgreen',
    layers.Dense: 'orange',
    layers.Dropout: 'red',
    layers.Flatten: 'yellow',
    layers.BatchNormalization: 'purple',
    layers.InputLayer: 'gray',
    layers.Activation: 'lightblue'
}


# Вариант 1: Кастомная визуализация с вертикальными прямоугольниками
def create_custom_vertical_blocks_visualization(model, filename='model_vertical_blocks.png'):
    """
    Создает горизонтальную диаграмму с вертикальными прямоугольниками-слоями
    """
    try:
        # Получаем информацию о слоях
        layers_info = []
        for i, layer in enumerate(model.layers):
            layer_type = layer.__class__.__name__

            # Получаем выходную форму
            try:
                if hasattr(layer, 'output_shape'):
                    output_shape = layer.output_shape
                else:
                    output_shape = "Unknown"
            except:
                output_shape = "Unknown"

            # Получаем количество параметров
            try:
                params = layer.count_params()
            except:
                params = 0

            layers_info.append({
                'name': layer.name,
                'type': layer_type,
                'output_shape': output_shape,
                'params': params,
                'index': i
            })

        # Создаем изображение
        num_layers = len(layers_info)
        block_width = 80  # Ширина прямоугольника
        block_height = 150  # Высота прямоугольника (вертикальный!)
        spacing = 30  # Расстояние между прямоугольниками

        # Ширина изображения: (блок + отступ) * количество слоев
        img_width = num_layers * (block_width + spacing) + spacing
        img_height = 400  # Высота изображения

        # Создаем белое изображение
        img = Image.new('RGB', (img_width, img_height), 'white')
        draw = ImageDraw.Draw(img)

        # Пытаемся загрузить шрифт
        try:
            font_small = ImageFont.truetype("arial.ttf", 10)
            font_medium = ImageFont.truetype("arial.ttf", 12)
        except:
            font_small = ImageFont.load_default()
            font_medium = ImageFont.load_default()

        # Рисуем каждый слой
        for i, layer_info in enumerate(layers_info):
            x = spacing + i * (block_width + spacing)
            y = (img_height - block_height) // 2  # Центрируем по вертикали

            # Выбираем цвет для слоя
            layer_type = layer_info['type']
            color = 'lightgray'  # Цвет по умолчанию

            # Ищем соответствующий класс в color_map
            for layer_class, layer_color in color_map.items():
                if layer_class.__name__ == layer_type:
                    color = layer_color
                    break

            # Рисуем вертикальный прямоугольник
            draw.rectangle([x, y, x + block_width, y + block_height],
                           fill=color, outline='black', width=2)

            # Добавляем номер слоя сверху
            draw.text((x + 5, y - 20), f"#{i + 1}", fill='black', font=font_medium)

            # Добавляем тип слоя внутри прямоугольника (вертикально)
            type_text = layer_type
            # Если тип слишком длинный, сокращаем
            if len(type_text) > 10:
                type_text = type_text[:8] + ".."

            # Пишем текст вертикально, поворачивая каждый символ (для вертикальности надписи)
            # Но проще - горизонтальный текст внутри вертикального прямоугольника
            text_y = y + 20
            draw.text((x + 10, text_y), type_text, fill='black', font=font_small)

            # Добавляем информацию о выходной форме
            if isinstance(layer_info['output_shape'], tuple):
                shape_str = str(layer_info['output_shape'][1:])  # Убираем batch_size
                if len(shape_str) > 15:
                    shape_str = shape_str[:12] + "..."
                draw.text((x + 10, text_y + 20), shape_str, fill='black', font=font_small)

            # Добавляем количество параметров
            params_str = f"{layer_info['params']:,}"
            if len(params_str) > 10:
                params_str = params_str[:7] + "..."
            draw.text((x + 10, text_y + 40), params_str, fill='black', font=font_small)

            # Рисуем стрелку соединения (кроме последнего слоя)
            if i < num_layers - 1:
                arrow_x = x + block_width + spacing // 2
                arrow_y = img_height // 2
                # Рисуем стрелку вправо
                draw.line([arrow_x - 5, arrow_y, arrow_x + 5, arrow_y], fill='black', width=2)
                draw.polygon([(arrow_x + 10, arrow_y),
                              (arrow_x + 5, arrow_y - 5),
                              (arrow_x + 5, arrow_y + 5)], fill='black')

        # Сохраняем изображение
        img.save(filename, dpi=(300, 300))
        print(f"✓ Кастомная визуализация с вертикальными блоками сохранена в '{filename}'")
        return True

    except Exception as e:
        print(f"✗ Кастомная визуализация не сработала: {e}")
        return False


# Вариант 2: Используем plot_model с кастомными настройками стилей
def plot_with_custom_styles(model, filename='model_custom_styles.png'):
    """Используем plot_model с настройками для вертикальных блоков"""
    try:
        from tensorflow.keras.utils import plot_model

        # Создаем временный файл с dot-форматом
        from tensorflow.keras.utils import model_to_dot

        dot = model_to_dot(
            model,
            show_shapes=True,
            show_layer_names=True,
            show_layer_activations=True,
            expand_nested=True,
            rankdir='LR'  # Горизонтальная ориентация
        )

        # Кастомизируем стили узлов (слоев) для вертикальных прямоугольников
        for node in dot.get_nodes():
            # Устанавливаем форму прямоугольника
            node.attr['shape'] = 'rectangle'
            # Делаем прямоугольник вертикальным (высота > ширины)
            node.attr['width'] = '1.0'  # Ширина
            node.attr['height'] = '2.0'  # Высота (больше ширины = вертикальный)
            node.attr['style'] = 'filled'

            # Цвет в зависимости от типа слоя
            label = node.attr.get('label', '')
            if 'Conv2D' in label:
                node.attr['fillcolor'] = 'skyblue'
            elif 'MaxPooling' in label:
                node.attr['fillcolor'] = 'lightgreen'
            elif 'Dense' in label:
                node.attr['fillcolor'] = 'orange'
            elif 'Dropout' in label:
                node.attr['fillcolor'] = 'red'
            elif 'Flatten' in label:
                node.attr['fillcolor'] = 'yellow'
            elif 'BatchNormalization' in label:
                node.attr['fillcolor'] = 'purple'
            else:
                node.attr['fillcolor'] = 'lightgray'

        # Сохраняем в файл
        dot.format = 'png'
        dot.render(filename.replace('.png', ''), cleanup=True)
        print(f"✓ Кастомизированный plot_model сохранен в '{filename}'")
        return True

    except Exception as e:
        print(f"✗ Кастомизированный plot_model не сработал: {e}")
        return False


# Вариант 3: Модифицируем visualkeras для вертикальных блоков
def plot_with_visualkeras_vertical_blocks(model, filename='model_visualkeras_vertical_blocks.png'):
    """Используем visualkeras с модификацией для вертикальных блоков"""
    try:
        import visualkeras

        # Создаем функцию для кастомизации отрисовки слоев
        def custom_draw_layer(draw, layer, x, y, width, height, color):
            """Рисуем вертикальный прямоугольник (height > width)"""
            # Здесь width и height - это базовые размеры
            # Делаем прямоугольник вертикальным, меняя местами width и height
            return draw.rectangle([x, y, x + height, y + width],  # Меняем местами!
                                  fill=color, outline='black', width=2)

        # Визуализируем с кастомными параметрами
        visualkeras.layered_view(
            model,
            to_file=filename,
            legend=True,
            spacing=40,
            scale_xy=1.5,
            draw_volume=False,  # Отключаем 3D эффект для простоты
            color_map=color_map,
            # Не можем напрямую передать функцию отрисовки, но можем попробовать с параметрами
        )
        print(f"✓ Visualkeras визуализация сохранена в '{filename}'")
        print("  (примечание: для полного контроля используйте кастомную визуализацию)")
        return True
    except Exception as e:
        print(f"✗ Visualkeras не сработал: {e}")
        return False


# Используем все методы
print("\n" + "=" * 60)
print("СОЗДАНИЕ ВИЗУАЛИЗАЦИЙ С ВЕРТИКАЛЬНЫМИ ПРЯМОУГОЛЬНИКАМИ")
print("=" * 60 + "\n")

# 1. Кастомная визуализация (наиболее контролируемый вариант)
print("1. Кастомная визуализация с вертикальными блоками...")
create_custom_vertical_blocks_visualization(model, 'model_vertical_blocks.png')

# 2. Plot_model с кастомными стилями
print("\n2. Plot_model с кастомными стилями...")
plot_with_custom_styles(model, 'model_custom_styles.png')

# 3. Visualkeras
print("\n3. Visualkeras...")
plot_with_visualkeras_vertical_blocks(model, 'model_visualkeras_vertical_blocks.png')

# 4. Текстовое описание (для информации)
print("\n4. Создание текстового описания...")
from tensorflow.keras.utils import plot_model

# Обычный plot_model для сравнения
try:
    plot_model(model, to_file='model_standard.png', show_shapes=True, rankdir='LR')
    print("✓ Стандартный plot_model сохранен для сравнения")
except Exception as e:
    print(f"✗ Стандартный plot_model не сработал: {e}")

print("\n" + "=" * 60)
print("ГОТОВО! Проверьте созданные файлы:")
print("- model_vertical_blocks.png (кастомная с вертикальными блоками)")
print("- model_custom_styles.png (plot_model с кастомными стилями)")
print("- model_visualkeras_vertical_blocks.png (visualkeras)")
print("- model_standard.png (стандартный для сравнения)")
print("=" * 60)