import os

dataset_path = 'data/hagrid-classification-512p'

total = 0
for class_name in os.listdir(dataset_path):
    class_path = os.path.join(dataset_path, class_name)
    if os.path.isdir(class_path):
        count = len([f for f in os.listdir(class_path)
                    if f.endswith(('.jpeg', '.jpg', '.png'))])
        total += count
        print(f"{class_name}: {count}")

print(f"\nВсего изображений: {total:,}")