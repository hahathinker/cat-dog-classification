"""
data_preprocess.py - 对读入的图片进行预处理：归一化、数据增强、划分数据集等
使用 PyTorch 的 Dataset / DataLoader
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import cv2


# ============ 数据增强与预处理 ============
# 训练集：随机翻转、旋转、颜色抖动等数据增强
train_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 验证/测试集：只做缩放和归一化
eval_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class CatDogDataset(Dataset):
    """
    猫狗图片数据集
    支持 BGR (OpenCV) 或 RGB 格式的 numpy 数组
    """

    def __init__(self, images, labels, transform=None):
        """
        images: numpy 数组 (N, H, W, C), BGR格式 (OpenCV)
        labels: list of int, 0=猫, 1=狗
        transform: torchvision transforms
        """
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]  # (H, W, C) BGR
        label = self.labels[idx]

        # OpenCV 读取的是 BGR，转为 RGB
        img_rgb = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2RGB)

        if self.transform:
            img_tensor = self.transform(img_rgb)
        else:
            # 默认转为 tensor 并归一化
            img_tensor = eval_transform(img_rgb)

        return img_tensor, torch.tensor(label, dtype=torch.long)


def create_dataloaders(images, labels, batch_size=32, train_ratio=0.7, val_ratio=0.15,
                       random_seed=42):
    """
    划分训练集、验证集、测试集，并创建 DataLoader
    参数:
        images: numpy数组 (N, H, W, C)
        labels: list of int
        batch_size: 批次大小
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        random_seed: 随机种子
    返回:
        train_loader, val_loader, test_loader, 以及各数据集的样本数
    """
    from sklearn.model_selection import train_test_split

    np.random.seed(random_seed)

    # 先划分训练+验证 和 测试
    X_temp, X_test, y_temp, y_test = train_test_split(
        images, labels, test_size=1 - train_ratio - val_ratio,
        random_state=random_seed, stratify=labels
    )

    # 再从训练+验证中划分训练和验证
    val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio_adjusted,
        random_state=random_seed, stratify=y_temp
    )

    print(f"数据集划分: 训练集 {len(X_train)} 张, 验证集 {len(X_val)} 张, 测试集 {len(X_test)} 张")

    # 创建 Dataset
    train_dataset = CatDogDataset(X_train, y_train, transform=train_transform)
    val_dataset = CatDogDataset(X_val, y_val, transform=eval_transform)
    test_dataset = CatDogDataset(X_test, y_test, transform=eval_transform)

    # 创建 DataLoader
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader, (len(X_train), len(X_val), len(X_test))


def preprocess_pipeline(txt_path, batch_size=32):
    """
    完整的预处理流水线：
    1. 读入图片 (调用 img_read)
    2. 划分数据集
    3. 创建 DataLoader
    """
    from img_read import load_all

    base_dir = os.path.dirname(os.path.abspath(__file__))
    if not os.path.isabs(txt_path):
        txt_path = os.path.join(base_dir, '..', 'input', 'img_paths.txt')
        txt_path = os.path.normpath(txt_path)

    image_paths, labels, images = load_all(txt_path, target_size=(224, 224))

    if len(images) == 0:
        raise RuntimeError("没有成功加载任何图片！")

    train_loader, val_loader, test_loader, counts = create_dataloaders(
        images, labels, batch_size=batch_size
    )

    return train_loader, val_loader, test_loader, counts, image_paths, labels, images


if __name__ == "__main__":
    # 测试预处理流水线
    train_loader, val_loader, test_loader, counts, paths, labels, _ = preprocess_pipeline(
        '../input/img_paths.txt', batch_size=32
    )
    print(f"训练批次: {len(train_loader)}, 验证批次: {len(val_loader)}, 测试批次: {len(test_loader)}")

    # 查看一个批次
    for images_batch, labels_batch in train_loader:
        print(f"批次图像形状: {images_batch.shape}, 标签: {labels_batch[:5]}")
        break