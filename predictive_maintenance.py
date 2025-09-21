import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

# مرحله 1: تولید داده ساختگی (شبیه‌سازی داده‌های سنسور بلبرینگ)
# ویژگی‌ها: ارتعاش (vibration), دما (temperature), سرعت (speed)
# برچسب: 0 = سالم, 1 = معیوب (نزدیک به شکست)
np.random.seed(42)
num_samples = 1000
vibration_healthy = np.random.normal(1.0, 0.2, num_samples // 2)
vibration_faulty = np.random.normal(3.0, 0.5, num_samples // 2)
temperature_healthy = np.random.normal(50, 5, num_samples // 2)
temperature_faulty = np.random.normal(80, 10, num_samples // 2)
speed_healthy = np.random.normal(1000, 100, num_samples // 2)
speed_faulty = np.random.normal(1200, 150, num_samples // 2)

X_healthy = np.column_stack((vibration_healthy, temperature_healthy, speed_healthy))
X_faulty = np.column_stack((vibration_faulty, temperature_faulty, speed_faulty))
X = np.vstack((X_healthy, X_faulty))
y = np.array([0] * (num_samples // 2) + [1] * (num_samples // 2))

# نرمال‌سازی داده‌ها
X_mean = np.mean(X, axis=0)
X_std = np.std(X, axis=0)
X = (X - X_mean) / X_std

# تبدیل به تنسورهای PyTorch
X_tensor = torch.tensor(X, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.long)

# تقسیم به train/test (80/20)
train_size = int(0.8 * num_samples)
X_train, X_test = X_tensor[:train_size], X_tensor[train_size:]
y_train, y_test = y_tensor[:train_size], y_tensor[train_size:]

# DataLoader
train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# مرحله 2: تعریف مدل شبکه عصبی
class BearingFaultClassifier(nn.Module):
    def __init__(self):
        super(BearingFaultClassifier, self).__init__()
        self.fc1 = nn.Linear(3, 64)  # ورودی: 3 ویژگی
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 2)  # خروجی: 2 کلاس (سالم/معیوب)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

model = BearingFaultClassifier()

# مرحله 3: آموزش مدل
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs = 50
train_losses = []
train_accuracies = []

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = correct / total
    train_losses.append(epoch_loss)
    train_accuracies.append(epoch_acc)
    
    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.4f}')

# مرحله 4: ارزیابی روی test set
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for inputs, labels in test_loader:
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

test_accuracy = correct / total
print(f'Test Accuracy: {test_accuracy:.4f}')

# مرحله 5: Visualization
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Training Loss')
plt.title('Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(train_accuracies, label='Training Accuracy')
plt.title('Training Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.savefig('training_curves.png')  # ذخیره برای GitHub
plt.show()  # نمایش در محیط محلی