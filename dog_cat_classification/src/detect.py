"""
detect.py - 使用训练后的神经网络对 img_paths.txt 中所有图像进行分类
分类结果输出到 ../output/out_results.csv
每行: 分类结果 (0=猫, 1=狗), 分类耗时(毫秒)
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
import time
import csv
import torch
import numpy as np
import cv2

# 将当前目录加入路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from img_read import read_image_paths, load_images
from build_network import get_model
from data_preprocess import eval_transform


def load_trained_model(weights_path, model_name='resnet18', device=None):
    """
    加载训练好的模型权重
    参数:
        weights_path: 权重文件路径
        model_name: 模型名称
        device: 运行设备
    返回:
        model: 加载权重后的模型
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 构建模型
    model = get_model(model_name, num_classes=2, freeze_backbone=False)
    model = model.to(device)

    # 加载权重
    if os.path.exists(weights_path):
        checkpoint = torch.load(weights_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"加载训练权重 (最佳val_acc={checkpoint.get('best_val_acc', 'N/A')})")
        else:
            model.load_state_dict(checkpoint)
            print("加载权重文件")
    else:
        print(f"警告: 权重文件不存在 ({weights_path})，将使用未训练的模型")

    model.eval()
    return model, device


def classify_single_image(model, image, device, transform=None):
    """
    对单张图片进行分类
    参数:
        model: 训练好的模型
        image: BGR格式图片 (H, W, C) 或 numpy数组
        device: 运行设备
        transform: torchvision 变换
    返回:
        predicted_class: 0=猫, 1=狗
        elapsed_ms: 分类耗时 (毫秒)
    """
    # 转换 BGR -> RGB
    if image.shape[-1] == 3:
        img_rgb = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_BGR2RGB)
    else:
        img_rgb = image.astype(np.uint8)

    # 预处理
    if transform:
        img_tensor = transform(img_rgb)
    else:
        from torchvision import transforms
        default_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        img_tensor = default_transform(img_rgb)

    img_tensor = img_tensor.unsqueeze(0).to(device)  # 增加batch维度

    # 推理并计时
    start_time = time.time()
    with torch.no_grad():
        outputs = model(img_tensor)
        _, predicted = torch.max(outputs, 1)
    end_time = time.time()

    elapsed_ms = (end_time - start_time) * 1000.0  # 转换为毫秒
    predicted_class = predicted.item()

    return predicted_class, elapsed_ms


def detect_all(txt_path, weights_path, output_csv, model_name='resnet18'):
    """
    对 txt 文件中所有图片进行分类，输出CSV
    参数:
        txt_path: 图片路径文件
        weights_path: 模型权重文件
        output_csv: 输出CSV文件路径
        model_name: 模型名称
    返回:
        results: list of (predicted_class, elapsed_ms)
    """
    # 获取绝对路径
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if not os.path.isabs(txt_path):
        txt_path = os.path.join(base_dir, '..', 'input', 'img_paths.txt')
        txt_path = os.path.normpath(txt_path)
    if not os.path.isabs(weights_path):
        weights_path = os.path.join(base_dir, '..', 'weights', 'weight_dog_cat.pt')
        weights_path = os.path.normpath(weights_path)
    if not os.path.isabs(output_csv):
        output_csv = os.path.join(base_dir, '..', 'output', 'out_results.csv')
        output_csv = os.path.normpath(output_csv)

    print("=" * 60)
    print("猫狗图片分类检测")
    print("=" * 60)
    print(f"图片路径文件: {txt_path}")
    print(f"权重文件: {weights_path}")
    print(f"输出文件: {output_csv}")

    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    # 加载模型
    print("\n[1/3] 加载模型...")
    model, device = load_trained_model(weights_path, model_name)
    print(f"设备: {device}")

    # 读取图片路径
    print("\n[2/3] 读取图片路径...")
    image_paths, true_labels = read_image_paths(txt_path)
    print(f"共 {len(image_paths)} 张图片")

    # 逐张分类
    print("\n[3/3] 开始分类...")
    results = []
    total_start = time.time()

    for i, img_path in enumerate(image_paths):
        # 加载图片
        img = cv2.imread(img_path)
        if img is None:
            print(f"  警告: 无法读取 {img_path}，使用默认分类 0")
            results.append((0, 0.0))
            continue

        # 缩放到224x224
        img_resized = cv2.resize(img, (224, 224))

        # 分类
        pred_class, elapsed_ms = classify_single_image(model, img_resized, device, eval_transform)
        results.append((pred_class, elapsed_ms))

        if (i + 1) % 100 == 0:
            print(f"  进度: {i + 1}/{len(image_paths)}")

    total_time = time.time() - total_start
    print(f"\n分类完成！共 {len(results)} 张，总耗时 {total_time:.2f}s")

    # 写入CSV
    print(f"\n写入结果到 {output_csv}...")
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # 写入表头
        writer.writerow(['class', 'time_ms'])
        for pred_class, elapsed_ms in results:
            writer.writerow([pred_class, f"{elapsed_ms:.3f}"])

    print("CSV 写入完成！")

    # 统计准确率（如果有真实标签）
    if true_labels:
        correct = sum(1 for (pred, _), true in zip(results, true_labels) if pred == true)
        acc = correct / len(true_labels) if true_labels else 0
        print(f"\n分类准确率: {correct}/{len(true_labels)} = {acc:.4f}")

    # 统计分类分布
    cat_count = sum(1 for pred, _ in results if pred == 0)
    dog_count = sum(1 for pred, _ in results if pred == 1)
    print(f"预测分布: 猫={cat_count}, 狗={dog_count}")

    # 显示耗时统计
    times = [t for _, t in results]
    if times:
        print(f"平均分类耗时: {np.mean(times):.3f} ms")
        print(f"最大耗时: {np.max(times):.3f} ms")
        print(f"最小耗时: {np.min(times):.3f} ms")

    print(f"\n结果已保存到: {output_csv}")
    return results


if __name__ == "__main__":
    detect_all('../input/img_paths.txt', '../weights/weight_dog_cat.pt', '../output/out_results.csv')