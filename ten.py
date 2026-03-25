import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import random

# 设置随机种子保证可复现
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 数据集加载
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)


# ---------- 模型定义 ----------
class BaseCNN(nn.Module):
    def __init__(self):
        super(BaseCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class DropoutCNN(BaseCNN):
    def __init__(self, dropout_rate=0.5):
        super(DropoutCNN, self).__init__()
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class BatchNormCNN(BaseCNN):
    def __init__(self):
        super(BatchNormCNN, self).__init__()
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class FractionalPoolingCNN(BaseCNN):
    def __init__(self):
        super(FractionalPoolingCNN, self).__init__()
        self.pool1 = nn.AdaptiveAvgPool2d((14, 14))
        self.pool2 = nn.AdaptiveAvgPool2d((7, 7))

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool1(x)
        x = self.relu(self.conv2(x))
        x = self.pool2(x)
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# 残差块（用于 Stochastic Depth）
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )
        self.drop_prob = 0.5  # 保留概率，实际为1 - 丢弃概率

    def forward(self, x, training=True):
        if training and random.random() < self.drop_prob:
            return x
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(residual)
        out = self.relu(out)
        return out


class StochasticDepthCNN(nn.Module):
    def __init__(self, num_blocks=3, keep_prob=0.5):
        super(StochasticDepthCNN, self).__init__()
        # 初始卷积和池化，下采样到14x14
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(2, 2)
        # 第二个卷积，将通道数提升到64，保持14x14
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        # 堆叠残差块，所有块输入输出均为64通道，尺寸14x14
        self.blocks = nn.ModuleList()
        for _ in range(num_blocks):
            self.blocks.append(ResidualBlock(64, 64, stride=1))
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, 10)
        self.keep_prob = keep_prob

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = self.relu(self.bn2(self.conv2(x)))
        training = self.training
        for block in self.blocks:
            block.drop_prob = 1 - self.keep_prob
            x = block(x, training)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


# ---------- 训练与评估函数 ----------
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * data.size(0)
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += data.size(0)
    avg_loss = total_loss / total
    acc = correct / total
    return avg_loss, acc


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            total_loss += loss.item() * data.size(0)
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += data.size(0)
    avg_loss = total_loss / total
    acc = correct / total
    return avg_loss, acc


def train_model(model, train_loader, test_loader, epochs=10, lr=0.001, weight_decay=0.0):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    train_losses = []
    test_accs = []
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        train_losses.append(train_loss)
        test_accs.append(test_acc)
        print(f"Epoch {epoch:2d}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.4f}, Test Acc={test_acc:.4f}")
    return train_losses, test_accs


# ---------- 主程序 ----------
if __name__ == '__main__':
    # 创建 DataLoader，设置 num_workers=0 避免多进程问题
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0)

    # 配置字典
    configs = {
        'baseline': {
            'model': BaseCNN,
            'kwargs': {},
            'optim_kwargs': {'lr': 0.001, 'weight_decay': 0.0}
        },
        'weight_decay': {
            'model': BaseCNN,
            'kwargs': {},
            'optim_kwargs': {'lr': 0.001, 'weight_decay': 1e-4}
        },
        'dropout': {
            'model': DropoutCNN,
            'kwargs': {'dropout_rate': 0.5},
            'optim_kwargs': {'lr': 0.001, 'weight_decay': 0.0}
        },
        'batchnorm': {
            'model': BatchNormCNN,
            'kwargs': {},
            'optim_kwargs': {'lr': 0.001, 'weight_decay': 0.0}
        },
        'stochastic_depth': {
            'model': StochasticDepthCNN,
            'kwargs': {'num_blocks': 3, 'keep_prob': 0.5},
            'optim_kwargs': {'lr': 0.001, 'weight_decay': 0.0}
        },
        'fractional_pooling': {
            'model': FractionalPoolingCNN,
            'kwargs': {},
            'optim_kwargs': {'lr': 0.001, 'weight_decay': 0.0}
        }
    }

    results = {}
    train_losses_all = {}
    test_accs_all = {}

    for name, cfg in configs.items():
        print(f"\n=== Training {name} ===")
        model = cfg['model'](**cfg['kwargs'])
        train_losses, test_accs = train_model(model, train_loader, test_loader, epochs=10, **cfg['optim_kwargs'])
        results[name] = test_accs[-1]
        train_losses_all[name] = train_losses
        test_accs_all[name] = test_accs

    # 可视化
    plt.figure(figsize=(10, 5))
    for name, losses in train_losses_all.items():
        plt.plot(range(1, len(losses) + 1), losses, label=name)
    plt.xlabel('Epoch')
    plt.ylabel('Training Loss')
    plt.title('Training Loss Curves')
    plt.legend()
    plt.grid(True)
    plt.savefig('loss_curves.png')
    plt.show()

    plt.figure(figsize=(10, 5))
    for name, accs in test_accs_all.items():
        plt.plot(range(1, len(accs) + 1), accs, label=name)
    plt.xlabel('Epoch')
    plt.ylabel('Test Accuracy')
    plt.title('Test Accuracy Curves')
    plt.legend()
    plt.grid(True)
    plt.savefig('acc_curves.png')
    plt.show()

    df = pd.DataFrame(list(results.items()), columns=['Method', 'Test Accuracy'])
    print("\n=== Final Test Accuracy ===")
    print(df.to_string(index=False))
    df.to_csv('accuracy_comparison.csv', index=False)