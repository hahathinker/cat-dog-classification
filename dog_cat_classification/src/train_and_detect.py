"""
一站式训练和检测脚本 - 优化版
改进: 8:1:1划分, 更多epoch, 更好超参, 输出训练耗时
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
import time
import csv
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import random

# ==================== 配置 ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TXT_PATH = os.path.join(BASE_DIR, '..', 'input', 'img_paths.txt')
WEIGHTS_PATH = os.path.join(BASE_DIR, '..', 'weights', 'weight_dog_cat.pt')
OUTPUT_CSV = os.path.join(BASE_DIR, '..', 'output', 'out_results.csv')
TRAIN_HISTORY_CSV = os.path.join(BASE_DIR, '..', 'output', 'train_history.csv')

os.makedirs(os.path.dirname(WEIGHTS_PATH), exist_ok=True)
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED = 42
EPOCHS = 12
BATCH_SIZE = 32
LR = 1e-3
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print(f"设备: {DEVICE}")
print(f"配置: Epochs={EPOCHS}, Batch={BATCH_SIZE}, LR={LR}, 划分={TRAIN_RATIO}:{VAL_RATIO}:{1-TRAIN_RATIO-VAL_RATIO}")

# ==================== 数据加载 ====================
def load_data(txt_path):
    paths, labels = [], []
    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            paths.append(line)
            labels.append(0 if 'cat' in os.path.basename(line).lower() else 1)
    images = []
    valid_idx = []
    for i, p in enumerate(paths):
        img = cv2.imread(p)
        if img is not None and img.size > 0:
            img = cv2.resize(img, (224, 224))
            images.append(img)
            valid_idx.append(i)
    paths = [paths[i] for i in valid_idx]
    labels = [labels[i] for i in valid_idx]
    print(f"加载 {len(images)} 张图片 (猫: {labels.count(0)}, 狗: {labels.count(1)})")
    return np.array(images, dtype=np.uint8), np.array(labels), paths


# ==================== 数据集 & 数据增强 ====================
train_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomRotation(degrees=20),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

eval_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class ImgDataset(Dataset):
    def __init__(self, imgs, labels, transform=None):
        self.imgs = imgs
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        img_rgb = cv2.cvtColor(self.imgs[idx], cv2.COLOR_BGR2RGB)
        if self.transform:
            img_rgb = self.transform(img_rgb)
        return img_rgb, torch.tensor(self.labels[idx], dtype=torch.long)


def split_data(images, labels):
    """分层采样 8:1:1"""
    cat_idx = [i for i, l in enumerate(labels) if l == 0]
    dog_idx = [i for i, l in enumerate(labels) if l == 1]
    random.shuffle(cat_idx)
    random.shuffle(dog_idx)

    def _split(lst):
        n = len(lst)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)
        return lst[:n_train], lst[n_train:n_train + n_val], lst[n_train + n_val:]

    cat_t, cat_v, cat_te = _split(cat_idx)
    dog_t, dog_v, dog_te = _split(dog_idx)

    train_idx = cat_t + dog_t
    val_idx = cat_v + dog_v
    test_idx = cat_te + dog_te
    random.shuffle(train_idx)
    random.shuffle(val_idx)
    random.shuffle(test_idx)

    print(f"训练集 {len(train_idx)} | 验证集 {len(val_idx)} | 测试集 {len(test_idx)}")
    return train_idx, val_idx, test_idx


# ==================== 模型 ====================
def build_model():
    """尝试ResNet18，失败则用增强自定义CNN"""
    try:
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # 冻结前3层
        frozen_layers = 0
        for name, param in model.named_parameters():
            if frozen_layers < 60:
                param.requires_grad = False
                frozen_layers += 1
            else:
                param.requires_grad = True
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),
            nn.Linear(256, 2),
        )
        print("使用 ResNet18 (部分冻结)")
    except Exception as e:
        print(f"ResNet18不可用({e})，使用增强自定义CNN")
        model = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(512, 256), nn.ReLU(), nn.BatchNorm1d(256),
            nn.Dropout(0.4),
            nn.Linear(256, 2),
        )

    total_p = sum(p.numel() for p in model.parameters())
    trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"参数: 总 {total_p:,}, 可训练 {trainable_p:,}")
    return model


# ==================== 训练 ====================
def train():
    print("\n" + "=" * 60)
    print("开始训练")
    print("=" * 60)

    images, labels, _ = load_data(TXT_PATH)
    train_idx, val_idx, test_idx = split_data(images, labels)

    train_ds = ImgDataset(images[train_idx], labels[train_idx], train_transform)
    val_ds = ImgDataset(images[val_idx], labels[val_idx], eval_transform)
    test_ds = ImgDataset(images[test_idx], labels[test_idx], eval_transform)

    train_ldr = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_ldr = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_ldr = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = build_model().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    train_start = time.time()
    best_val_acc = 0

    # 初始化训练历史记录文件
    history_file = open(TRAIN_HISTORY_CSV, 'w', encoding='utf-8', newline='')
    history_writer = csv.writer(history_file)
    history_writer.writerow(['epoch', 'train_loss', 'val_loss', 'val_acc', 'epoch_time_s'])

    for epoch in range(EPOCHS):
        epoch_start = time.time()

        # 训练
        model.train()
        train_loss = 0
        for imgs, lbs in train_ldr:
            imgs, lbs = imgs.to(DEVICE), lbs.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(imgs), lbs)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        train_loss /= len(train_ds)

        # 验证
        model.eval()
        val_loss, correct = 0, 0
        with torch.no_grad():
            for imgs, lbs in val_ldr:
                imgs, lbs = imgs.to(DEVICE), lbs.to(DEVICE)
                out = model(imgs)
                val_loss += criterion(out, lbs).item() * imgs.size(0)
                correct += (out.argmax(1) == lbs).sum().item()
        val_loss /= len(val_ds)
        val_acc = correct / len(val_ds)

        scheduler.step()
        epoch_time = time.time() - epoch_start

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
            }, WEIGHTS_PATH)

        print(f"Epoch {epoch+1:2d}/{EPOCHS} | "
              f"TrainLoss: {train_loss:.4f} | ValLoss: {val_loss:.4f} | "
              f"ValAcc: {val_acc:.4f} | Time: {epoch_time:.1f}s")

        # 写入训练历史
        history_writer.writerow([epoch + 1, f"{train_loss:.4f}", f"{val_loss:.4f}",
                                 f"{val_acc:.4f}", f"{epoch_time:.1f}"])

    # 关闭历史文件
    history_file.close()

    train_total_time = time.time() - train_start
    print(f"\n训练完成！耗时: {train_total_time:.1f}s | 最佳验证准确率: {best_val_acc:.4f}")

    # 加载最佳模型
    checkpoint = torch.load(WEIGHTS_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # 测试集评估
    correct = 0
    with torch.no_grad():
        for imgs, lbs in test_ldr:
            imgs, lbs = imgs.to(DEVICE), lbs.to(DEVICE)
            correct += (model(imgs).argmax(1) == lbs).sum().item()
    test_acc = correct / len(test_ds)
    print(f"测试集准确率: {correct}/{len(test_ds)} = {test_acc:.4f}")

    # 将测试准确率和总耗时追加到历史文件
    with open(TRAIN_HISTORY_CSV, 'a', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['test_accuracy', f"{test_acc:.4f}"])
        w.writerow(['total_time_s', f"{train_total_time:.1f}"])

    return model


# ==================== 检测 ====================
def detect(model):
    print("\n" + "=" * 60)
    print("开始检测")
    print("=" * 60)

    model.eval()
    paths, true_labels = [], []
    with open(TXT_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                paths.append(line)
                true_labels.append(0 if 'cat' in os.path.basename(line).lower() else 1)

    print(f"共 {len(paths)} 张图片")
    results = []
    infer_start = time.time()

    for i, p in enumerate(paths):
        img = cv2.imread(p)
        if img is None:
            results.append((0, 0.0))
            continue
        img = cv2.resize(img, (224, 224))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_tensor = eval_transform(img_rgb).unsqueeze(0).to(DEVICE)

        t0 = time.time()
        with torch.no_grad():
            pred = model(img_tensor).argmax(1).item()
        elapsed = (time.time() - t0) * 1000

        results.append((pred, elapsed))
        if (i + 1) % 100 == 0:
            print(f"  进度: {i+1}/{len(paths)}")

    infer_total = time.time() - infer_start
    print(f"检测完成！耗时: {infer_total:.1f}s")

    # 写CSV
    with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['class', 'time_ms'])
        for pred, t in results:
            w.writerow([pred, f"{t:.3f}"])

    # 统计
    correct = sum(1 for (p, _), t in zip(results, true_labels) if p == t)
    times = [t for _, t in results]
    print(f"\n准确率: {correct}/{len(paths)} = {correct/len(paths):.4f}")
    print(f"预测: 猫={sum(1 for p,_ in results if p==0)}, 狗={sum(1 for p,_ in results if p==1)}")
    print(f"真实: 猫={true_labels.count(0)}, 狗={true_labels.count(1)}")
    print(f"耗时: 平均 {np.mean(times):.3f}ms, 最大 {np.max(times):.3f}ms, 最小 {np.min(times):.3f}ms")
    print(f"结果已保存: {OUTPUT_CSV}")


if __name__ == "__main__":
    model = train()
    detect(model)
    print("\n全部完成！")