import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import re
import seaborn as sns

gesture_map_inv = {}


def analyze_dataset_structure_v2(base_path='archive/leapGestRecog'):
    """Анализирует структуру датасета с учетом имен жестов"""

    print("=" * 70)
    print(" АНАЛИЗ СТРУКТУРЫ ДАТАСЕТА")
    print("=" * 70)

    if not os.path.exists(base_path):
        print(f"Путь не существует: {base_path}")
        return None, None, None, None

    # 1. Находим всех людей (папки с цифрами 00-09)
    people_folders = []
    for item in os.listdir(base_path):
        item_path = os.path.join(base_path, item)
        if os.path.isdir(item_path) and item.isdigit() and len(item) == 2:
            people_folders.append(item)

    people_folders.sort()
    print(f"\n НАЙДЕНО ЛЮДЕЙ: {len(people_folders)}")
    print(f"Люди: {people_folders}")

    # 2. Находим все уникальные жесты по первому человеку
    if people_folders:
        first_person = people_folders[0]
        person_path = os.path.join(base_path, first_person)

        print(f"\n АНАЛИЗ ПЕРВОГО ЧЕЛОВЕКА ({first_person}):")

        gesture_folders_raw = []
        for item in os.listdir(person_path):
            item_path = os.path.join(person_path, item)
            if os.path.isdir(item_path):
                gesture_folders_raw.append(item)

        gesture_folders_raw.sort()
        print(f"  Найдено папок с жестами: {len(gesture_folders_raw)}")
        print(f"  Входные имена папок: {gesture_folders_raw}")

        # 3. Извлекаем информацию о жестах
        gesture_info = {}
        for gesture_folder in gesture_folders_raw:
            # Пример: "01_palm" в номер: "01", название: "palm"
            match = re.match(r'(\d+)_(.+)', gesture_folder)
            if match:
                gesture_num = match.group(1)
                gesture_name = match.group(2)
                gesture_info[gesture_folder] = {
                    'number': gesture_num,
                    'name': gesture_name,
                    'display': f"{gesture_num}_{gesture_name}"
                }
            else:
                gesture_info[gesture_folder] = {
                    'number': gesture_folder,
                    'name': gesture_folder,
                    'display': gesture_folder
                }

        gesture_folders = list(gesture_folders_raw)  # Сохраняем оригинальные имена папок

        # 4. Проверяем один жест
        if gesture_folders:
            first_gesture = gesture_folders[0]
            gesture_path = os.path.join(person_path, first_gesture)

            # Считаем фото в этом жесте
            png_files = [f for f in os.listdir(gesture_path)
                         if f.lower().endswith('.png')]

            print(f"\n  ПРОВЕРКА ЖЕСТА '{first_gesture}':")
            print(f"    Файлов PNG: {len(png_files)}")

            if png_files:
                # Покажем пример файла
                sample_file = png_files[0]
                print(f"    Пример файла: {sample_file}")

                # Загрузим для проверки
                img_path = os.path.join(gesture_path, sample_file)
                img = cv2.imread(img_path)
                if img is not None:
                    print(f"    Размер изображения: {img.shape[1]}x{img.shape[0]}")

    # 5. Подсчитаем общую статистику
    print(f"\n ПОДСЧЕТ ОБЩЕЙ СТАТИСТИКИ...")

    total_gestures = len(gesture_folders) if 'gesture_folders' in locals() else 0
    total_images = 0
    stats = {}

    # Проверим первых 3 человека для скорости
    for person in people_folders[:3]:
        person_path = os.path.join(base_path, person)
        stats[person] = {}

        for gesture in gesture_folders:
            gesture_path = os.path.join(person_path, gesture)
            if os.path.exists(gesture_path):
                # Считаем PNG файлы
                png_count = 0
                for file in os.listdir(gesture_path):
                    if file.lower().endswith('.png'):
                        png_count += 1

                stats[person][gesture] = png_count
                total_images += png_count

    # Вычисляем статистику
    if len(people_folders[:3]) > 0 and total_gestures > 0:
        avg_per_gesture = total_images // (len(people_folders[:3]) * total_gestures)
    else:
        avg_per_gesture = 0

    print(f"\n ИТОГОВАЯ СТАТИСТИКА:")
    print(f"  Всего людей: {len(people_folders)}")
    print(f"  Всего жестов у каждого: {total_gestures}")
    print(f"  Фото на каждый жест у каждого человека: {avg_per_gesture}")
    print(f"  Ориентировочно всего: {avg_per_gesture * total_gestures * len(people_folders)} изображений")

    return base_path, people_folders, gesture_folders, gesture_info


def load_all_images_with_shuffling(base_path, people_folders, gesture_folders, seed=42):
    """Загружает ВСЕ изображения (по 200 на жест для каждого человека) и перемешивает"""

    print("\n" + "=" * 70)
    print(" ЗАГРУЗКА ВСЕХ 20000 ИЗОБРАЖЕНИЙ С ПЕРЕМЕШИВАНИЕМ")
    print("=" * 70)

    # Сортируем жесты для правильного маппинга
    gesture_folders_sorted = sorted(gesture_folders)

    # Создаем маппинг жестов на числовые метки
    gesture_to_label = {}
    for idx, gesture in enumerate(gesture_folders_sorted):
        gesture_to_label[gesture] = idx

    print(f"\n МАППИНГ ЖЕСТОВ НА МЕТКИ:")
    for gesture, label in gesture_to_label.items():
        print(f"  {gesture} → класс {label}")

    # Собираем ВСЕ пути к изображениям
    print("\n Сбор всех путей к изображениям...")

    all_image_paths = []
    all_labels = []
    all_persons = []
    all_gestures = []

    total_expected = len(people_folders) * len(gesture_folders_sorted) * 200  # 10×10×200=20000

    print(f"  Ожидается всего: {total_expected:,} изображений")
    print("  Это может занять несколько минут...")

    for person_idx, person in enumerate(people_folders):
        person_path = os.path.join(base_path, person)

        if not os.path.exists(person_path):
            print(f" Пропускаем несуществующего человека: {person}")
            continue

        print(f"  Человек {person} ({person_idx + 1}/{len(people_folders)})...")

        for gesture_idx, gesture in enumerate(gesture_folders_sorted):
            gesture_path = os.path.join(person_path, gesture)

            if not os.path.exists(gesture_path):
                print(f" Нет жеста {gesture} у человека {person}")
                continue

            # Находим ВСЕ PNG файлы
            png_files = [f for f in os.listdir(gesture_path)
                         if f.lower().endswith('.png')]

            # Сортируем для воспроизводимости
            png_files.sort()

            # Берем ВСЕ файлы (должно быть 200)
            for png_file in png_files:
                img_path = os.path.join(gesture_path, png_file)
                all_image_paths.append(img_path)
                all_labels.append(gesture_to_label[gesture])
                all_persons.append(person)
                all_gestures.append(gesture)

            if len(png_files) > 0:
                print(f"    {gesture}: {len(png_files)} фото")

    print(f"\n  Найдено {len(all_image_paths):,} изображений")

    if len(all_image_paths) < total_expected * 0.9:  # Если меньше 90% от ожидаемого
        print(f"    ВНИМАНИЕ: Загружено только {len(all_image_paths):,} из {total_expected:,} ожидаемых изображений")
        print(f"     Возможно, в датасете не все по 200 фото")

    print(f"\n Перемешивание {len(all_image_paths):,} путей к файлам (seed={seed})...")
    indices = np.arange(len(all_image_paths))
    np.random.seed(seed)
    np.random.shuffle(indices)

    # Применяем перемешивание
    all_image_paths = [all_image_paths[i] for i in indices]
    all_labels = [all_labels[i] for i in indices]
    all_persons = [all_persons[i] for i in indices]
    all_gestures = [all_gestures[i] for i in indices]

    print(f"  Проверка перемешивания (первые 10 меток): {all_labels[:10]}")

    # Теперь загружаем уже перемешанные изображения
    print(f"\n   Загрузка изображений (это займет время)...")

    X = []
    y = []
    persons = []
    gestures = []

    # Прогресс-бар
    total_to_load = len(all_image_paths)

    for i, img_path in enumerate(all_image_paths):

        if i % 1000 == 0 and i > 0:
            print(f"    Загружено {i:,}/{total_to_load:,} изображений ({i / total_to_load * 100:.1f}%)...")

        img = cv2.imread(img_path)

        if img is not None:
            # Предобработка
            img_resized = cv2.resize(img, (128, 128))
            img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
            img_normalized = img_rgb / 255.0

            X.append(img_normalized)
            y.append(all_labels[i])
            persons.append(all_persons[i])
            gestures.append(all_gestures[i])
        else:
            print(f"    Не удалось загрузить: {img_path}")

    X_array = np.array(X)
    y_array = np.array(y)
    person_array = np.array(persons)
    gesture_array = np.array(gestures)

    print(f"\n ЗАГРУЗКА ВСЕХ ДАННЫХ ЗАВЕРШЕНА!")
    print(f"  Всего изображений: {X_array.shape[0]:,}")
    print(f"  Размер изображений: {X_array.shape[1:]}")
    print(f"  Уникальных жестов: {len(np.unique(y_array))}")
    print(f"  Уникальных людей: {len(np.unique(person_array))}")

    # Проверка перемешивания
    print(f"\n ПРОВЕРКА ПЕРЕМЕШИВАНИЯ:")
    print(f"  Первые 20 меток: {y_array[:20]}")
    print(f"  Уникальные в первых 50: {np.unique(y_array[:50])}")

    # Статистика по классам
    print(f"\n РАСПРЕДЕЛЕНИЕ ПО КЛАССАМ (после перемешивания):")
    unique_labels = np.unique(y_array)
    for label in unique_labels:
        count = np.sum(y_array == label)
        gesture_name = [k for k, v in gesture_to_label.items() if v == label][0]
        print(f"  Класс {label} ({gesture_name}): {count:,} изображений")

    # Статистика по людям
    print(f"\n  РАСПРЕДЕЛЕНИЕ ПО ЛЮДЯМ:")
    unique_persons = np.unique(person_array)
    for person in unique_persons:
        count = np.sum(person_array == person)
        print(f"  Человек {person}: {count:,} изображений")

    return X_array, y_array, person_array, gesture_array, gesture_to_label


def create_train_val_test_split_by_person(X, y, persons,
                                          val_people=['06', '07'],  # ВАЛИДАЦИОННАЯ выборка
                                          test_people=['08', '09']):  # ТЕСТОВАЯ выборка
    """Создает разделение данных по людям: train/val/test"""

    print("\n" + "=" * 70)
    print(" СОЗДАНИЕ РАЗДЕЛЕНИЯ ДАННЫХ ПО ЛЮДЯМ (TRAIN/VAL/TEST)")
    print("=" * 70)

    print(f"\n Разделение по людям:")
    print(f"  Train люди: все кроме {val_people + test_people}")
    print(f"  Val люди:   {val_people}")
    print(f"  Test люди:  {test_people}")

    # Маски для разделения
    train_mask = ~np.isin(persons, val_people + test_people)
    val_mask = np.isin(persons, val_people)
    test_mask = np.isin(persons, test_people)

    # Разделяем данные
    X_train = X[train_mask]
    y_train = y[train_mask]
    persons_train = persons[train_mask]

    X_val = X[val_mask]
    y_val = y[val_mask]
    persons_val = persons[val_mask]

    X_test = X[test_mask]
    y_test = y[test_mask]
    persons_test = persons[test_mask]

    print(f"\n  РАЗМЕРЫ ДАТАСЕТОВ:")
    print(f"  Train: {X_train.shape[0]:,} изображений")
    print(f"  Val:   {X_val.shape[0]:,} изображений")
    print(f"  Test:  {X_test.shape[0]:,} изображений")

    total = X_train.shape[0] + X_val.shape[0] + X_test.shape[0]
    print(
        f"  Соотношение: {X_train.shape[0] / total:.1%} / {X_val.shape[0] / total:.1%} / {X_test.shape[0] / total:.1%}")

    print(f"\n  ЛЮДИ В ВЫБОРКАХ:")
    print(f"  Train: {np.unique(persons_train)}")
    print(f"  Val:   {np.unique(persons_val)}")
    print(f"  Test:  {np.unique(persons_test)}")

    # Проверяем нет ли пересечений
    print(f"\n  ПРОВЕРКА ПЕРЕСЕЧЕНИЙ:")
    train_people_set = set(np.unique(persons_train))
    val_people_set = set(np.unique(persons_val))
    test_people_set = set(np.unique(persons_test))

    print(f"  Train и Val:   {train_people_set.intersection(val_people_set)}")
    print(f"  Train и Test:  {train_people_set.intersection(test_people_set)}")
    print(f"  Val и Test:    {val_people_set.intersection(test_people_set)}")

    if (train_people_set.intersection(val_people_set) or
            train_people_set.intersection(test_people_set) or
            val_people_set.intersection(test_people_set)):
        print("  ВНИМАНИЕ: Есть пересечения людей между выборками!")
    else:
        print("  Пересечений нет! Subject-wise split корректен.")

    # Проверяем распределение классов
    print(f"\n  РАСПРЕДЕЛЕНИЕ КЛАССОВ:")
    for cls in range(10):
        train_count = np.sum(y_train == cls)
        val_count = np.sum(y_val == cls)
        test_count = np.sum(y_test == cls)
        print(f"  Класс {cls}: {train_count:,} train, {val_count:,} val, {test_count:,} test")

    return (X_train, X_val, X_test,
            y_train, y_val, y_test,
            persons_train, persons_val, persons_test)


def save_structured_dataset_with_val(X_train, X_val, X_test,
                                     y_train, y_val, y_test,
                                     persons_train, persons_val, persons_test,
                                     gesture_map, output_dir='gesture_dataset_structured'):
    """Сохраняет структурированный датасет с валидационной выборкой"""

    os.makedirs(output_dir, exist_ok=True)

    print(f"\n  СОХРАНЕНИЕ ДАТАСЕТА С ВАЛИДАЦИЕЙ В: {output_dir}/")

    # Сохраняем все данные
    np.save(os.path.join(output_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(output_dir, 'X_val.npy'), X_val)
    np.save(os.path.join(output_dir, 'X_test.npy'), X_test)

    np.save(os.path.join(output_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(output_dir, 'y_val.npy'), y_val)
    np.save(os.path.join(output_dir, 'y_test.npy'), y_test)

    np.save(os.path.join(output_dir, 'persons_train.npy'), persons_train)
    np.save(os.path.join(output_dir, 'persons_val.npy'), persons_val)
    np.save(os.path.join(output_dir, 'persons_test.npy'), persons_test)

    # Сохраняем маппинг жестов
    with open(os.path.join(output_dir, 'gesture_mapping.txt'), 'w') as f:
        for gesture, label in gesture_map.items():
            f.write(f"{gesture} -> {label}\n")

    # Сохраняем информацию о датасете
    with open(os.path.join(output_dir, 'dataset_info.txt'), 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("ИНФОРМАЦИЯ О ДАТАСЕТЕ ЖЕСТОВ\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"Размеры выборок:\n")
        f.write(f"  Train: {X_train.shape[0]:,} изображений\n")
        f.write(f"  Val:   {X_val.shape[0]:,} изображений\n")
        f.write(f"  Test:  {X_test.shape[0]:,} изображений\n\n")

        f.write(f"Люди в выборках:\n")
        f.write(f"  Train: {np.unique(persons_train)}\n")
        f.write(f"  Val:   {np.unique(persons_val)}\n")
        f.write(f"  Test:  {np.unique(persons_test)}\n\n")

        f.write(f"Маппинг жестов:\n")
        for gesture, label in gesture_map.items():
            f.write(f"  {gesture} -> класс {label}\n")

    print(f"    Файлы сохранены:")
    print(f"     X_train.npy ({X_train.shape[0]:,} изображений)")
    print(f"     X_val.npy   ({X_val.shape[0]:,} изображений)")
    print(f"     X_test.npy  ({X_test.shape[0]:,} изображений)")
    print(f"     y_train.npy, y_val.npy, y_test.npy - метки")
    print(f"     persons_train.npy, persons_val.npy, persons_test.npy - информация о людях")
    print(f"     gesture_mapping.txt - соответствие жестов и меток")
    print(f"     dataset_info.txt - полная информация о датасете")


def visualize_sample_distribution(X_train, y_train, persons_train, gesture_map):
    """Визуализирует распределение образцов в датасете"""

    print("\n" + "=" * 70)
    print("  ВИЗУАЛИЗАЦИЯ РАСПРЕДЕЛЕНИЯ ОБРАЗЦОВ")
    print("=" * 70)

    os.makedirs('preparation_plots', exist_ok=True)

    # 1. Визуализация первых N образцов (чтобы увидеть перемешивание)
    n_samples_to_show = 15

    fig, axes = plt.subplots(3, 5, figsize=(20, 8))
    axes = axes.flatten()

    for i in range(n_samples_to_show):
        if i < len(X_train):
            axes[i].imshow(X_train[i])
            axes[i].set_title(f'№{i}: кл.{y_train[i]}', fontsize=16)
            axes[i].axis('off')
        else:
            axes[i].axis('off')

    plt.suptitle(f'Первые {n_samples_to_show} образцов (после перемешивания)', fontsize=18, y=1.00)
    plt.tight_layout()
    plt.savefig('preparation_plots/sample_distribution.png', dpi=150, bbox_inches='tight')
    plt.show()

    # 2. Heatmap распределения классов по людям
    plt.figure(figsize=(12, 8))

    unique_persons = np.unique(persons_train)
    unique_classes = np.unique(y_train)

    heatmap_data = np.zeros((len(unique_persons), len(unique_classes)))

    for i, person in enumerate(unique_persons):
        for j, cls in enumerate(unique_classes):
            mask = (persons_train == person) & (y_train == cls)
            heatmap_data[i, j] = np.sum(mask)

    # Создаем подписи для классов
    class_labels = []
    for cls in unique_classes:
        gesture_name = [k for k, v in gesture_map.items() if v == cls][0]
        class_labels.append(f'{cls}\n{gesture_name.split("_")[1]}')

    sns.heatmap(heatmap_data, annot=True, fmt='.0f', cmap='YlOrRd',
                xticklabels=class_labels,
                yticklabels=[f'Чел. {p}' for p in unique_persons])

    plt.title('Распределение жестов по людям (обучающая выборка)', fontsize=14)
    plt.xlabel('Жесты (класс + название)', fontsize=12)
    plt.ylabel('Люди', fontsize=12)
    plt.tight_layout()
    plt.savefig('preparation_plots/person_gesture_heatmap.png', dpi=150, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    dataset_path = 'archive/leapGestRecog'

    print("=" * 70)
    print(" ЗАПУСК ОБРАБОТКИ ПОЛНОГО ДАТАСЕТА (20000 изображений)")
    print("=" * 70)

    # 1. Анализируем структуру
    base_path, people_folders, gesture_folders, gesture_info = analyze_dataset_structure_v2(dataset_path)

    if not base_path:
        print("  Не удалось проанализировать датасет")
        exit(1)

    # 2. Загружаем все данные (по 200 фото на жест для каждого человека)
    print("\n" + "=" * 70)
    print("  ЗАГРУЗКА ВСЕХ 20000 ИЗОБРАЖЕНИЙ")
    print("=" * 70)

    X, y, persons, gestures, gesture_map = load_all_images_with_shuffling(
        base_path, people_folders, gesture_folders,
        seed=42
    )

    # 4. Создаем обратное маппинг
    gesture_map_inv = {v: k for k, v in gesture_map.items()}

    if X is not None:
        # 5. Создаем разделение данных по людям (TRAIN/VAL/TEST)
        X_train, X_val, X_test, y_train, y_val, y_test, persons_train, persons_val, persons_test = create_train_val_test_split_by_person(
            X, y, persons,
            val_people=['06', '07'],  # Валидация на людях 06,07
            test_people=['08', '09']  # Тест на людях 08,09
        )

        # 6. Визуализируем распределение
        visualize_sample_distribution(X_train, y_train, persons_train, gesture_map)

        # 7. Сохраняем структурированный датасет
        save_structured_dataset_with_val(
            X_train, X_val, X_test,
            y_train, y_val, y_test,
            persons_train, persons_val, persons_test,
            gesture_map
        )

        print("\n" + "=" * 70)
        print("  ПОЛНЫЙ ДАТАСЕТ ГОТОВ ДЛЯ ОБУЧЕНИЯ!")
        print("=" * 70)