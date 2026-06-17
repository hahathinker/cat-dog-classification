"""
train.py - 划分训练集、验证集、测试集并训练神经网络
训练后的权重保存到 ../weights/weight_dog_cat.pt
"""

# 必须在import torch/cv2之前设置，否则OpenMP冲突会导致崩溃
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np

# 将当前目录加入路径，以便导入同目录模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from img_read import load_all
from data_preprocess import create_dataloaders, CatDogDataset, eval_transform, train_transform
from build_network import get_model


def compute_accuracy(outputs, labels):
    """计算准确率"""
    _, preds = torch.max(outputs, 1)
    correct = (preds == labels).sum().item()
    return correct / labels.size(0)


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """训练一个epoch"""
    model.train()
    running_loss = 0.0
    running_acc = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        running_acc += compute_accuracy(outputs, labels) * images.size(0)

    epoch_loss = running_loss / len(train_loader.dataset)
    epoch_acc = running_acc / len(train_loader.dataset)
    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device):
    """验证"""
    model.eval()
    running_loss = 0.0
    running_acc = 0.0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            running_acc += compute_accuracy(outputs, labels) * images.size(0)

    epoch_loss = running_loss / len(val_loader.dataset)
    epoch_acc = running_acc / len(val_loader.dataset)
    return epoch_loss, epoch_acc


def train_model(txt_path, num_epochs=15, batch_size=32, learning_rate=1e-3,
                model_name='resnet18', freeze_backbone=True, unfreeze_after=5):
    """
    训练主函数
    参数:
        txt_path: 图片路径文件
        num_epochs: 训练轮数
        batch_size: 批次大小
        learning_rate: 学习率
        model_name: 模型名称 ('resnet18' 或 'custom')
        freeze_backbone: 是否冻结骨干网络
        unfreeze_after: 多少个epoch后解冻骨干网络 (0表示不解冻)
    返回:
        model: 训练好的模型
    """
    # 获取绝对路径
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if not os.path.isabs(txt_path):
        txt_path = os.path.join(base_dir, '..', 'input', 'img_paths.txt')
        txt_path = os.path.normpath(txt_path)

    weights_dir = os.path.join(base_dir, '..', 'weights')
    os.makedirs(weights_dir, exist_ok=True)
    weights_path = os.path.join(weights_dir, 'weight_dog_cat.pt')
    weights_path = os.path.normpath(weights_path)

    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")
    print(f"权重保存路径: {weights_path}")

    # 1. 加载数据
    print("\n[1/4] 加载图片数据...")
    image_paths, labels, images = load_all(txt_path, target_size=(224, 224))
    print(f"总图片数: {len(images)}")

    # 2. 划分数据集并创建DataLoader
    print("\n[2/4] 预处理与数据加载器...")
    train_loader, val_loader, test_loader, counts = create_dataloaders(
        images, labels, batch_size=batch_size
    )

    # 3. 构建模型
    print("\n[3/4] 构建模型...")
    model = get_model(model_name, num_classes=2, freeze_backbone=freeze_backbone)
    model = model.to(device)

    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3, verbose=True)

    # 4. 训练
    print("\n[4/4] 开始训练...")
    print(f"{'Epoch':<6} {'Train Loss':<12} {'Train Acc':<10} {'Val Loss':<12} {'Val Acc':<10} {'Time'}")
    print("-" * 65)

    best_val_acc = 0.0

    for epoch in range(num_epochs):
        start_time = time.time()

        # 可选：在指定epoch后解冻骨干网络
        if unfreeze_after > 0 and epoch == unfreeze_after:
            print(f"--- Epoch {epoch+1}: 解冻骨干网络 ---")
            for param in model.parameters():
                param.requires_grad = True
            # 解冻后用更小学习率
            for param_group in optimizer.param_groups:
                param_group['lr'] = learning_rate * 0.1

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        scheduler.step(val_acc)

        epoch_time = time.time() - start_time

        print(f"{epoch+1:<6} {train_loss:<12.4f} {train_acc:<10.4f} {val_loss:<12.4f} {val_acc:<10.4f} {epoch_time:.1f}s")

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'best_val_acc': best_val_acc,
            }, weights_path)
            print(f"    => 保存最佳模型 (val_acc={val_acc:.4f})")

    print(f"\n训练完成！最佳验证准确率: {best_val_acc:.4f}")

    # 加载最佳模型
    checkpoint = torch.load(weights_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    # 在测试集上评估
    test_loss, test_acc = validate(model, test_loader, criterion, device)
    print(f"测试集准确率: {test_acc:.4f}")

    return model


if __name__ == "__main__":
    # 设置OpenMP环境变量，避免多库冲突
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
    # 使用自定义CNN（更轻量，避免ResNet18内存问题）
    train_model('../input/img_paths.txt', num_epochs=5, batch_size=16,
                model_name='custom', freeze_backbone=False)
