"""
img_read.py - 从 ../input/img_paths.txt 读入图片路径并加载到内存
返回: image_paths (list), labels (list), images (list of numpy arrays)
"""

import os
import re
import cv2
import numpy as np


def read_image_paths(txt_path):
    """
    读取图片路径文件，返回路径列表和对应标签
    标签规则: 路径中包含 'cat' -> 0 (猫), 包含 'dog' -> 1 (狗)
    """
    image_paths = []
    labels = []

    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            image_paths.append(line)
            # 根据路径/文件名判断标签
            if 'cat' in os.path.basename(line).lower():
                labels.append(0)
            elif 'dog' in os.path.basename(line).lower():
                labels.append(1)
            else:
                # 兜底：根据目录名判断
                if 'cat' in line.lower():
                    labels.append(0)
                elif 'dog' in line.lower():
                    labels.append(1)
                else:
                    labels.append(-1)  # 未知

    return image_paths, labels


def load_images(image_paths, target_size=(224, 224)):
    """
    批量加载图片到内存，并缩放到目标尺寸
    返回 numpy 数组 (N, H, W, C) BGR格式
    """
    images = []
    valid_indices = []

    for i, path in enumerate(image_paths):
        img = cv2.imread(path)
        if img is not None and img.size > 0:
            img = cv2.resize(img, target_size)
            images.append(img)
            valid_indices.append(i)

    images = np.array(images, dtype=np.float32)
    return images, valid_indices


def load_all(txt_path, target_size=(224, 224)):
    """
    主函数：读入所有图片路径和标签，加载图片
    返回:
        image_paths: 原始路径列表
        labels: 标签列表 (0=猫, 1=狗)
        images: numpy数组 (N, H, W, C)
    """
    # 获取txt文件的绝对路径
    if not os.path.isabs(txt_path):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        txt_path = os.path.join(base_dir, '..', 'input', 'img_paths.txt')
        txt_path = os.path.normpath(txt_path)

    image_paths, labels = read_image_paths(txt_path)
    images, valid_indices = load_images(image_paths, target_size)

    # 只保留成功加载的
    image_paths = [image_paths[i] for i in valid_indices]
    labels = [labels[i] for i in valid_indices]

    print(f"成功加载 {len(images)} 张图片 (猫: {labels.count(0)}, 狗: {labels.count(1)})")
    return image_paths, labels, images


if __name__ == "__main__":
    # 测试
    paths, labels, imgs = load_all('../input/img_paths.txt')
    print(f"图片形状: {imgs.shape}")
    print(f"标签分布: 猫={labels.count(0)}, 狗={labels.count(1)}")