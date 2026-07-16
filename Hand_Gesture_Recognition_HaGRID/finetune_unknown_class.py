# finetune_unknown_class.py
"""
Дообучение ResNet18 с добавлением класса unknown.
Загружает готовую модель (18 классов), заменяет fc на 19 классов,
замораживает backbone, обучает только классификатор.
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from tqdm import tqdm
import matplotlib.pyplot as plt
from datetime import datetime
import gc
import warnings

warnings.filterwarnings('ignore')

# ==================== НАСТРОЙКИ ====================
MODEL_PATH = "models/best_resnet18_128_20260516-155809.pth"  # Ваша обученная модель
HAGRID_DIR = 'hagrid_uint8'           # 18 классов
UNKNOWN_DIR = 'unknown_hagrid_uint8'   # 1 класс (unknown)
BATCH_SIZE = 32
NUM_EPOCHS = 5          # Мало эпох — только классификатор
LEARNING_RATE = 0.001   # Выше чем обычно — только последний слой
NUM_WORKERS = 0
WEIGHT_DECAY = 1e-4

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("=" * 80)
print(" ДООБУЧЕНИЕ С КЛАССОМ UNKNOWN (19 классов)")
print("=" * 80)
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# ==================== КОМБИНИРОВАННЫЙ ДАТАСЕТ ====================
class CombinedGestureDataset(Dataset):
    """
    Загружает данные из двух папок:
    - hagrid_uint8: классы 0-17 (18 жестов)
    - unknown_hagrid_uint8: класс 18 (unknown)
    """

    def __init__(self, hagrid_dir, unknown_dir, subset='train'):
        self.hagrid_dir = hagrid_dir
        self.unknown_dir = unknown_dir
        self.subset = subset

        # Загружаем метаданные
        hagrid_meta = np.load(os.path.join(hagrid_dir, 'metadata.npy'), allow_pickle=True).item()
        unknown_meta = np.load(os.path.join(unknown_dir, 'metadata.npy'), allow_pickle=True).item()

        self.num_classes = hagrid_meta['num_classes'] + unknown_meta['num_classes']  # 18 + 1 = 19
        self.hagrid_classes = hagrid_meta['num_classes']  # 18

        # Индексация Hagrid (классы 0-17)
        self.hagrid_indices = []
        hagrid_X_files = sorted([f for f in os.listdir(hagrid_dir)
                                 if f.startswith(f'X_{subset}') and f.endswith('.npy')])

        for file_idx, X_file in enumerate(hagrid_X_files):
            X_path = os.path.join(hagrid_dir, X_file)
            with open(X_path, 'rb') as f:
                version = np.lib.format.read_magic(f)
                shape, _, _ = np.lib.format._read_array_header(f, version)
                for i in range(shape[0]):
                    self.hagrid_indices.append(('hagrid', file_idx, i))

        # Индексация Unknown (класс 18)
        self.unknown_indices = []
        unknown_X_files = sorted([f for f in os.listdir(unknown_dir)
                                  if f.startswith(f'X_{subset}') and f.endswith('.npy')])

        for file_idx, X_file in enumerate(unknown_X_files):
            X_path = os.path.join(unknown_dir, X_file)
            with open(X_path, 'rb') as f:
                version = np.lib.format.read_magic(f)
                shape, _, _ = np.lib.format._read_array_header(f, version)
                for i in range(shape[0]):
                    self.unknown_indices.append(('unknown', file_idx, i))

        # Объединяем все индексы
        self.all_indices = self.hagrid_indices + self.unknown_indices

        # Кеш для файлов
        self._cache_hagrid = {'file_idx': -1, 'X_data': None, 'y_data': None}
        self._cache_unknown = {'file_idx': -1, 'X_data': None, 'y_data': None}

        # Файлы для быстрого доступа
        self.hagrid_X_files = hagrid_X_files
        self.hagrid_y_files = sorted([f for f in os.listdir(hagrid_dir)
                                      if f.startswith(f'y_{subset}') and f.endswith('.npy')])
        self.unknown_X_files = unknown_X_files
        self.unknown_y_files = sorted([f for f in os.listdir(unknown_dir)
                                       if f.startswith(f'y_{subset}') and f.endswith('.npy')])

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        print(f"  {subset.upper()}: {len(self.all_indices):,} изображений "
              f"(Hagrid: {len(self.hagrid_indices):,}, Unknown: {len(self.unknown_indices):,})")

    def __len__(self):
        return len(self.all_indices)

    def __getitem__(self, idx):
        source, file_idx, local_idx = self.all_indices[idx]

        if source == 'hagrid':
            if self._cache_hagrid['file_idx'] != file_idx:
                X_path = os.path.join(self.hagrid_dir, self.hagrid_X_files[file_idx])
                y_path = os.path.join(self.hagrid_dir, self.hagrid_y_files[file_idx])
                self._cache_hagrid['file_idx'] = file_idx
                self._cache_hagrid['X_data'] = np.load(X_path, mmap_mode='r')
                self._cache_hagrid['y_data'] = np.load(y_path, mmap_mode='r')

            img = self._cache_hagrid['X_data'][local_idx]
            label = int(self._cache_hagrid['y_data'][local_idx])  # 0-17

        else:  # unknown
            if self._cache_unknown['file_idx'] != file_idx:
                X_path = os.path.join(self.unknown_dir, self.unknown_X_files[file_idx])
                y_path = os.path.join(self.unknown_dir, self.unknown_y_files[file_idx])
                self._cache_unknown['file_idx'] = file_idx
                self._cache_unknown['X_data'] = np.load(X_path, mmap_mode='r')
                self._cache_unknown['y_data'] = np.load(y_path, mmap_mode='r')

            img = self._cache_unknown['X_data'][local_idx]
            label = 18  # Всегда класс 18 (unknown)

        img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.long)


# ==================== МОДЕЛЬ ====================
def create_model_19_classes(model_path):
    """Загружает модель 18 классов и расширяет до 19"""

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    # Создаём модель с 19 классами
    model = models.resnet18(weights=None)
    model.avgpool = nn.AdaptiveAvgPool2d((1, 1))
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(512, 512),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(512, 19)  # ← 19 классов
    )

    # Загружаем старые веса
    old_state = checkpoint['model_state_dict']

    # Копируем все веса КРОМЕ fc
    new_state = model.state_dict()
    for name, param in old_state.items():
        if 'fc' not in name:
            new_state[name].copy_(param)

    # Для fc слоя: копируем первые 18 классов, 19-й — случайный
    # fc.4.weight и fc.4.bias — последний Linear слой
    new_state['fc.4.weight'][:18] = old_state['fc.4.weight']  # 18 строк весов
    new_state['fc.4.bias'][:18] = old_state['fc.4.bias']      # 18 bias

    model.load_state_dict(new_state)

    # ЗАМОРАЖИВАЕМ backbone
    for name, param in model.named_parameters():
        if 'fc' not in name:
            param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    print(f"\n Модель 19 классов:")
    print(f"   Backbone: заморожен")
    print(f"   fc слой: обучается")
    print(f"   Обучаемых параметров: {trainable:,} / {total:,}")

    return model


# ==================== ОБУЧЕНИЕ ====================
def train_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc=f'Epoch {epoch:2d} Train', ncols=120)

    for inputs, labels in pbar:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        pbar.set_postfix({
            'Loss': f'{running_loss / (pbar.n + 1):.4f}',
            'Acc': f'{100. * correct / total:.1f}%'
        })

    return running_loss / len(loader), 100. * correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in tqdm(loader, desc='Validation', ncols=120, leave=False):
        inputs, labels = inputs.to(device), labels.to(device)

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / len(loader), 100. * correct / total


# ==================== MAIN ====================
def main():
    print("\n" + "=" * 80)
    print(" ЗАГРУЗКА ДАННЫХ")
    print("=" * 80)

    train_dataset = CombinedGestureDataset(HAGRID_DIR, UNKNOWN_DIR, 'train')
    val_dataset = CombinedGestureDataset(HAGRID_DIR, UNKNOWN_DIR, 'val')
    test_dataset = CombinedGestureDataset(HAGRID_DIR, UNKNOWN_DIR, 'test')

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())

    # Модель
    model = create_model_19_classes(MODEL_PATH).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    os.makedirs('models', exist_ok=True)

    print(f"\n НАЧАЛО ДООБУЧЕНИЯ ({NUM_EPOCHS} эпох)")

    best_val_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion,
                                            optimizer, device, epoch)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        print(f"\n Эпоха {epoch}/{NUM_EPOCHS}")
        print(f"   Train: Loss={train_loss:.4f}, Acc={train_acc:.2f}%")
        print(f"   Val:   Loss={val_loss:.4f}, Acc={val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
                'num_classes': 19,
                'history': history
            }, f'models/best_resnet18_19class_{timestamp}.pth')
            print(f"   ✓ Сохранена (Val Acc: {best_val_acc:.2f}%)")

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Тест
    print("\n" + "=" * 80)
    print(" ТЕСТИРОВАНИЕ")
    print("=" * 80)

    checkpoint = torch.load(f'models/best_resnet18_19class_{timestamp}.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    test_loss, test_acc = validate(model, test_loader, criterion, device)

    print(f"\n ИТОГИ")
    print(f"  Val Acc: {best_val_acc:.2f}%")
    print(f"  Test Acc: {test_acc:.2f}%")
    print(f"  Модель: models/best_resnet18_19class_{timestamp}.pth")


if __name__ == "__main__":
    main()