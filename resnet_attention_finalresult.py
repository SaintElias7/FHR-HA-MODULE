import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

# =========================
# Dilated ResNet18
# =========================
def convert_to_dilated_resnet(model):
    # layer3: dilation=2
    for block in model.layer3:
        block.conv1.stride = (1, 1)
        block.conv1.dilation = (2, 2)
        block.conv1.padding = (2, 2)

        block.conv2.dilation = (2, 2)
        block.conv2.padding = (2, 2)

        if block.downsample is not None:
            block.downsample[0].stride = (1, 1)

    # layer4: dilation=4
    for block in model.layer4:
        block.conv1.stride = (1, 1)
        block.conv1.dilation = (4, 4)
        block.conv1.padding = (4, 4)

        block.conv2.dilation = (4, 4)
        block.conv2.padding = (4, 4)

        if block.downsample is not None:
            block.downsample[0].stride = (1, 1)

    return model


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =========================
# CBAM
# =========================
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.fc(self.avg_pool(x)) +
                            self.fc(self.max_pool(x)))


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(x))


class CBAM(nn.Module):
    def __init__(self, in_planes):
        super().__init__()
        self.ca = ChannelAttention(in_planes)
        self.sa = SpatialAttention()

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


# =========================
# Data
# =========================
data_dir = './data_series_two_balance'

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

dataset = datasets.ImageFolder(data_dir, transform=transform)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# K-Fold
# =========================
k_folds = 5
kfold = KFold(n_splits=k_folds, shuffle=True)

accuracies, precisions, recalls, f1_scores = [], [], [], []
all_fold_labels, all_fold_preds = [], []

# =========================
# Training
# =========================
for fold, (train_idx, test_idx) in enumerate(kfold.split(dataset)):
    print(f"\n========== Fold {fold+1}/{k_folds} ==========")

    train_set = Subset(dataset, train_idx)
    test_set = Subset(dataset, test_idx)

    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=32, shuffle=False)

    #model = models.resnet18(pretrained=True)
    model = models.resnet18()
    model = convert_to_dilated_resnet(model)

    model.layer1[-1].add_module('cbam', CBAM(64))
    model.layer4[-1].add_module('cbam', CBAM(512))

    model.fc = nn.Linear(512, 2)
    model.to(device)

    print(f"Trainable params: {count_parameters(model)}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(), lr=0.001,
        momentum=0.9, weight_decay=1e-4
    )

    train_losses, train_accs = [], []

    # ---- Train ----
    for epoch in range(50):
        model.train()
        loss_sum, correct, total = 0, 0, 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()

            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item()
            _, pred = torch.max(out, 1)
            correct += (pred == y).sum().item()
            total += y.size(0)

        train_losses.append(loss_sum / len(train_loader))
        train_accs.append(correct / total)

        print(f"Epoch {epoch+1:03d} | "
              f"Loss {train_losses[-1]:.4f} | "
              f"Acc {train_accs[-1]:.4f}")

    # ---- Curves ----
    plt.figure()
    plt.plot(train_losses)
    plt.title(f'Fold {fold+1} Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid()
    plt.show()

    plt.figure()
    plt.plot(train_accs)
    plt.title(f'Fold {fold+1} Training Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.grid()
    plt.show()

    # ---- Test ----
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            _, pred = torch.max(out, 1)
            y_true.extend(y.cpu().numpy())
            y_pred.extend(pred.cpu().numpy())

    all_fold_labels.extend(y_true)
    all_fold_preds.extend(y_pred)

    acc = np.mean(np.array(y_true) == np.array(y_pred)) * 100
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    accuracies.append(acc)
    precisions.append(prec)
    recalls.append(rec)
    f1_scores.append(f1)

    print(classification_report(y_true, y_pred, target_names=dataset.classes,digits=4))

    # ---- Confusion Matrix ----
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(4, 4))
    sns.heatmap(cm, annot=True, fmt='d',
                xticklabels=dataset.classes,
                yticklabels=dataset.classes,
                cmap='Blues')
    plt.title(f'Confusion Matrix Fold {fold+1}')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.show()

# =========================
# Overall CM
# =========================
cm_all = confusion_matrix(all_fold_labels, all_fold_preds)
plt.figure(figsize=(5, 4))
sns.heatmap(cm_all, annot=True, fmt='d',
            xticklabels=dataset.classes,
            yticklabels=dataset.classes,
            cmap='Blues')
plt.title('Overall Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()

# =========================
# Final Stats
# =========================
print("\n========== Final Results ==========")
print(f"Accuracy: {np.mean(accuracies):.2f} ± {np.std(accuracies):.2f}")
print(f"Precision: {np.mean(precisions):.4f}")
print(f"Recall: {np.mean(recalls):.4f}")
print(f"F1-score: {np.mean(f1_scores):.4f}")
