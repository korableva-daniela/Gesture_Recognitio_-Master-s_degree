import os
import cv2
import matplotlib.pyplot as plt
import re


# Глобальные переменные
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
            # Пример: "01_palm" -> номер: "01", название: "palm"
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
    print(f"  Фото на каждый жест у каждого человека: ~{avg_per_gesture}")
    print(f"  Ориентировочно всего: ~{avg_per_gesture * total_gestures * len(people_folders)} изображений")

    return base_path, people_folders, gesture_folders, gesture_info


def visualize_gesture_names(base_path, people_folders, gesture_folders, gesture_info):
    """Визуализирует жесты с отображением их названий"""

    # Выберем несколько людей и жестов для показа
    people_to_show = people_folders[:3]  # Первые 3 человека
    gestures_to_show = gesture_folders[:5]  # Первые 5 жестов

    # Создаем фигуру
    fig, axes = plt.subplots(len(people_to_show), len(gestures_to_show),
                             figsize=(len(gestures_to_show) * 3, len(people_to_show) * 3))

    # Если только один человек, нужно адаптировать axes
    if len(people_to_show) == 1:
        axes = axes.reshape(1, -1)

    for person_idx, person in enumerate(people_to_show):
        person_path = os.path.join(base_path, person)

        for gesture_idx, gesture in enumerate(gestures_to_show):
            gesture_path = os.path.join(person_path, gesture)

            if not os.path.exists(gesture_path):
                axes[person_idx, gesture_idx].text(0.5, 0.5, "Нет данных",
                                                   ha='center', va='center')
                axes[person_idx, gesture_idx].axis('off')
                continue

            # Находим PNG файлы
            png_files = [f for f in os.listdir(gesture_path)
                         if f.lower().endswith('.png')]

            if not png_files:
                axes[person_idx, gesture_idx].text(0.5, 0.5, "Нет фото",
                                                   ha='center', va='center')
                axes[person_idx, gesture_idx].axis('off')
                continue

            # Берем пример из середины набора (не первый кадр)
            middle_idx = len(png_files) // 2
            img_path = os.path.join(gesture_path, png_files[middle_idx])
            img = cv2.imread(img_path)

            if img is not None:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                axes[person_idx, gesture_idx].imshow(img_rgb)
                axes[person_idx, gesture_idx].axis('off')

                # Подписи
                if person_idx == 0:  # Только для первой строки
                    gesture_display = gesture_info.get(gesture, {}).get('display', gesture)
                    axes[person_idx, gesture_idx].set_title(gesture_display, fontsize=14)

                if gesture_idx == 0:  # Только для первой колонки
                    axes[person_idx, gesture_idx].set_ylabel(f"Человек {person}", fontsize=30)
            else:
                axes[person_idx, gesture_idx].text(0.5, 0.5, "Ошибка\nзагрузки",
                                                   ha='center', va='center')
                axes[person_idx, gesture_idx].axis('off')

    plt.suptitle('Примеры жестов от разных людей', fontsize=25, y=0.98)
    plt.tight_layout()
    plt.savefig('gestures_with_names.png', dpi=150, bbox_inches='tight')
    plt.show()

def visualize_gestures_one_person(base_path, person_folder, gesture_folders, gesture_info):
    """Визуализирует все жесты одного конкретного человека"""

    # Создаем сетку 2x5 для 10 жестов
    fig, axes = plt.subplots(2, 5, figsize=(20, 6))
    axes = axes.flatten()  # Преобразуем в плоский массив для удобства

    person_path = os.path.join(base_path, person_folder)

    for gesture_idx, gesture in enumerate(gesture_folders[:10]):  # Только первые 10 жестов
        gesture_path = os.path.join(person_path, gesture)
        ax = axes[gesture_idx]  # Получаем текущую ось

        if not os.path.exists(gesture_path):
            ax.text(0.5, 0.5, "Нет данных", ha='center', va='center', fontsize=12)
            ax.axis('off')
            continue

        # Находим PNG файлы
        png_files = [f for f in os.listdir(gesture_path)
                     if f.lower().endswith('.png')]

        if not png_files:
            ax.text(0.5, 0.5, "Нет фото", ha='center', va='center', fontsize=12)
            ax.axis('off')
            continue

        # Берем пример из середины набора
        middle_idx = len(png_files) // 2
        img_path = os.path.join(gesture_path, png_files[middle_idx])
        img = cv2.imread(img_path)

        if img is not None:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ax.imshow(img_rgb)
            ax.axis('off')

            # Функция для извлечения чистого названия жеста
            def extract_gesture_name(gesture_str):
                """Извлекает чистое название жеста из строки"""
                # Если есть информация в gesture_info, используем ее
                if gesture_info.get(gesture_str, {}).get('display'):
                    return gesture_info[gesture_str]['display']

                # Разделяем по подчеркиваниям
                parts = gesture_str.split('_')

                # Пропускаем числовые части в начале (например, "4.04")
                clean_parts = []
                for part in parts:
                    # Пропускаем части, которые содержат точки и цифры (например, "4.04")
                    if '.' in part and any(char.isdigit() for char in part):
                        continue
                    # Пропускаем просто числа
                    if part.isdigit():
                        continue
                    clean_parts.append(part)

                # Если ничего не осталось, возвращаем оригинал
                if not clean_parts:
                    return gesture_str

                # Объединяем оставшиеся части через пробел с заглавной буквой
                name = ' '.join(clean_parts)
                return name.title()  # Делаем первую букву каждого слова заглавной

            gesture_name = extract_gesture_name(gesture)
            ax.set_title(f"{gesture_name}", fontsize=17, pad=15)
        else:
            ax.text(0.5, 0.5, "Ошибка\nзагрузки", ha='center', va='center', fontsize=12)
            ax.axis('off')

    # Добавляем общий заголовок
    plt.suptitle(f'Жесты человека: {person_folder}', fontsize=16, y=1.02)
    plt.tight_layout()

    # Сохраняем и показываем
    output_filename = f'gestures_{person_folder}.png'
    plt.savefig(output_filename, dpi=150, bbox_inches='tight')
    print(f"Изображение сохранено как: {output_filename}")
    plt.show()


# Если нужно сохранить совместимость со старой функцией, добавьте обертку:
def visualize_gesture_names_one_person(base_path, people_folders, gesture_folders, gesture_info):
    """Визуализирует жесты с отображением их названий (совместимая версия)"""

    # Берем первого человека из списка
    if isinstance(people_folders, list):
        person = people_folders[6]
    else:
        person = people_folders

    # Вызываем новую функцию
    visualize_gestures_one_person(base_path, person, gesture_folders, gesture_info)
if __name__ == "__main__":
    dataset_path = 'archive/leapGestRecog'

    print("=" * 70)
    print(" ЗАПУСК ОБРАБОТКИ ПОЛНОГО ДАТАСЕТА (20,000 изображений)")
    print("=" * 70)


    base_path, people_folders, gesture_folders, gesture_info = analyze_dataset_structure_v2(dataset_path)

    if not base_path:
        print(" Не удалось проанализировать датасет")
        exit(1)

    visualize_gesture_names(base_path, people_folders, gesture_folders, gesture_info)
    visualize_gesture_names_one_person(base_path, people_folders, gesture_folders, gesture_info)

