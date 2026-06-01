# quick_test_fixed_v2.py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


class ThreeBlockGestureCNN_FIXED(nn.Module):
    def __init__(self, num_classes=18):
        super(ThreeBlockGestureCNN_FIXED, self).__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.25)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.3)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.35)
        )

        self.gap = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3)
        )

        self.classifier = nn.Linear(128, num_classes)

        # 🔧 ИСПРАВЛЕНИЕ: НЕ ИНИЦИАЛИЗИРУЕМ ЯВНО!
        # PyTorch по умолчанию использует init.kaiming_uniform_ для Conv2d и Linear,
        # и init.constant_(1) для BatchNorm — это ОПТИМАЛЬНО для архитектур с BatchNorm!

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.gap(x)
        x = self.fc(x)
        x = self.classifier(x)
        return x


# Тест
print("=" * 60)
print("ТЕСТ ИСПРАВЛЕННОЙ МОДЕЛИ v2 (без явной инициализации)")
print("=" * 60)

X_batches = []
y_batches = []
for i in range(1, 6):
    X_batches.append(np.load(f'hagrid_uint8/X_train_batch_{i:04d}.npy'))
    y_batches.append(np.load(f'hagrid_uint8/y_train_batch_{i:04d}.npy'))

X_data = np.concatenate(X_batches)[:1000]
y_data = np.concatenate(y_batches)[:1000]

indices = np.random.permutation(len(X_data))
X_data = X_data[indices]
y_data = y_data[indices]

X_tensor = torch.from_numpy(X_data).permute(0, 3, 1, 2).float() / 255.0
y_tensor = torch.tensor([int(label) for label in y_data], dtype=torch.long)

dataset = TensorDataset(X_tensor, y_tensor)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

model = ThreeBlockGestureCNN_FIXED(num_classes=18)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0003, weight_decay=0.001)

print("\nОбучение 3 эпохи:")
for epoch in range(3):
    epoch_loss = 0
    correct = 0
    total = 0

    for inputs, labels in loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        epoch_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    acc = 100. * correct / total
    avg_loss = epoch_loss / len(loader)
    print(f"  Epoch {epoch + 1}: Loss={avg_loss:.4f}, Acc={acc:.1f}%")

    if epoch == 0:
        initial_loss = avg_loss

if avg_loss < initial_loss:
    print(f"\n✅ МОДЕЛЬ РАБОТАЕТ! Loss уменьшился с {initial_loss:.2f} до {avg_loss:.2f}")
else:
    print(f"\n❌ Loss не уменьшается ({initial_loss:.2f} → {avg_loss:.2f})")