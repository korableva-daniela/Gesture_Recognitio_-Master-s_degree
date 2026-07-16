# train_hand_detector.py
"""
Дообучение ResNet18 для детектора кисти (2 класса: hand / no_hand).
Backbone разморожен, обучается вся сеть.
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
DATA_DIR = 'hand_detector_uint8'
BATCH_SIZE = 32
NUM_EPOCHS = 10
LEARNING_RATE = 0.0001
NUM_WORKERS = 0
WEIGHT_DECAY = 1e-4

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("=" * 80)
print(" ДООБУЧЕНИЕ ДЕТЕКТОРА КИСТИ (2 класса)")
print("=" * 80)
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# ==================== ДАТАСЕТ ====================
class GestureDataset(Dataset):
    def __init__(self, data_dir, subset='train'):
        self.data_dir = data_dir
        self.subset = subset

        metadata_path = os.path.join(data_dir, 'metadata.npy')
        metadata = np.load(metadata_path, allow_pickle=True).item()
        self.num_classes = metadata['num_classes']

        self.X_files = sorted([f for f in os.listdir(data_dir)
                               if f.startswith(f'X_{subset}') and f.endswith('.npy')])
        self.y_files = sorted([f for f in os.listdir(data_dir)
                               if f.startswith(f'y_{subset}') and f.endswith('.npy')])

        self.indices = []
        for file_idx, X_file in enumerate(self.X_files):
            X_path = os.path.join(data_dir, X_file)
            with open(X_path, 'rb') as f:
                version = np.lib.format.read_magic(f)
                shape, _, _ = np.lib.format._read_array_header(f, version)
                for i in range(shape[0]):
                    self.indices.append((file_idx, i))

        self.total_size = len(self.indices)
        self._cache = {'file_idx': -1, 'X_data': None, 'y_data': None}

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        print(f"  {subset.upper()}: {self.total_size:,} изображений")

    def __len__(self):
        return self.total_size

    def __getitem__(self, idx):
        file_idx, local_idx = self.indices[idx]

        if self._cache['file_idx'] != file_idx:
            X_path = os.path.join(self.data_dir, self.X_files[file_idx])
            y_path = os.path.join(self.data_dir, self.y_files[file_idx])
            self._cache['file_idx'] = file_idx
            self._cache['X_data'] = np.load(X_path, mmap_mode='r')
            self._cache['y_data'] = np.load(y_path, mmap_mode='r')

        img = self._cache['X_data'][local_idx]
        label = int(self._cache['y_data'][local_idx])
        img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.long)


# ==================== МОДЕЛЬ ====================
def create_hand_detector():
    """ResNet18 с 2 классами, backbone разморожен"""
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # Замораживаем backbone
 #   for param in model.parameters():
 #      param.requires_grad = False

    model.avgpool = nn.AdaptiveAvgPool2d((1, 1))
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(512, 512),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(512, 2)
    )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"\n Детектор кисти:")
    print(f"   Backbone: разморожен")
    print(f"   fc слой: обучается (2 класса)")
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

    train_dataset = GestureDataset(DATA_DIR, 'train')
    val_dataset = GestureDataset(DATA_DIR, 'val')
    test_dataset = GestureDataset(DATA_DIR, 'test')

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())

    model = create_hand_detector().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    os.makedirs('models', exist_ok=True)

    print(f"\n НАЧАЛО ОБУЧЕНИЯ ({NUM_EPOCHS} эпох)")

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
                'num_classes': 2,
                'history': history
            }, f'models/best_hand_detector_unfrozen_{timestamp}.pth')
            print(f"   ✓ Сохранена (Val Acc: {best_val_acc:.2f}%)")

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n" + "=" * 80)
    print(" ТЕСТИРОВАНИЕ")
    print("=" * 80)

    checkpoint = torch.load(f'models/best_hand_detector_unfrozen_{timestamp}.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    test_loss, test_acc = validate(model, test_loader, criterion, device)

    print(f"\n ИТОГИ")
    print(f"  Val Acc: {best_val_acc:.2f}%")
    print(f"  Test Acc: {test_acc:.2f}%")
    print(f"  Модель: models/best_hand_detector_unfrozen_{timestamp}.pth")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    epochs_range = range(1, len(history['train_loss']) + 1)

    ax1.plot(epochs_range, history['train_loss'], label='Train Loss')
    ax1.plot(epochs_range, history['val_loss'], label='Val Loss')
    ax1.set_title('Loss')
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs_range, history['train_acc'], label='Train Acc')
    ax2.plot(epochs_range, history['val_acc'], label='Val Acc')
    ax2.axhline(y=best_val_acc, color='orange', linestyle='--', label=f'Best Val: {best_val_acc:.1f}%')
    ax2.set_title('Accuracy')
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.suptitle('Hand Detector (ResNet18, 2 classes)', fontweight='bold')
    plt.tight_layout()
    os.makedirs('logs', exist_ok=True)
    plt.savefig(f'logs/hand_detector_{timestamp}.png', dpi=150)
    plt.show()


if __name__ == "__main__":
    main()