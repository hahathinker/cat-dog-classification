"""
build_network.py - 使用PyTorch搭建CNN神经网络
采用 ResNet18 预训练模型 + 自定义全连接层做迁移学习
"""

import torch
import torch.nn as nn
from torchvision import models


def build_resnet18(num_classes=2, freeze_backbone=True):
    """
    构建基于 ResNet18 的猫狗分类网络
    参数:
        num_classes: 分类数 (猫=0, 狗=1)
        freeze_backbone: 是否冻结骨干网络权重
    返回:
        model: PyTorch 模型
    """
    # 加载预训练的 ResNet18
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    # 冻结骨干网络
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # 替换最后的全连接层
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes),
    )

    return model


def build_custom_cnn(num_classes=2):
    """
    自定义简单 CNN（备选方案）
    """
    model = nn.Sequential(
        # Block 1
        nn.Conv2d(3, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(2),

        # Block 2
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.MaxPool2d(2),

        # Block 3
        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(),
        nn.MaxPool2d(2),

        # Block 4
        nn.Conv2d(128, 256, kernel_size=3, padding=1),
        nn.BatchNorm2d(256),
        nn.ReLU(),
        nn.MaxPool2d(2),

        # Block 5
        nn.Conv2d(256, 512, kernel_size=3, padding=1),
        nn.BatchNorm2d(512),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((1, 1)),

        # 分类头
        nn.Flatten(),
        nn.Dropout(0.5),
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes),
    )
    return model


def get_model(model_name='resnet18', num_classes=2, freeze_backbone=True):
    """
    获取模型
    参数:
        model_name: 'resnet18' 或 'custom'
        num_classes: 分类数
        freeze_backbone: 是否冻结骨干网络 (仅对resnet18有效)
    """
    if model_name == 'resnet18':
        model = build_resnet18(num_classes, freeze_backbone)
        print(f"使用 ResNet18 (预训练, freeze={freeze_backbone})")
    elif model_name == 'custom':
        model = build_custom_cnn(num_classes)
        print("使用自定义 CNN")
    else:
        raise ValueError(f"未知模型: {model_name}")

    return model


if __name__ == "__main__":
    # 测试模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")

    model = get_model('resnet18')
    model = model.to(device)

    # 测试前向传播
    dummy_input = torch.randn(1, 3, 224, 224).to(device)
    output = model(dummy_input)
    print(f"输入形状: {dummy_input.shape}")
    print(f"输出形状: {output.shape}")
    print(f"预测: {torch.argmax(output, dim=1).item()}")

    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数: {total_params:,}, 可训练: {trainable_params:,}")