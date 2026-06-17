# 🐱🐶 猫狗图片分类系统 (Cat-Dog Image Classification)

基于 **PyTorch + ResNet18/Custom CNN** 的猫狗图像二分类系统，包含从数据采集到模型部署的完整流水线。

## 📋 项目概览

```
pr_week6/
├── crawl_baidu_images.py          # 百度图片爬虫脚本
├── images/                        # 图片数据集（.gitignore 排除）
│   ├── cat/                       # 猫图片（~300 张）
│   └── dog/                       # 狗图片（~300 张）
└── dog_cat_classification/
    ├── input/
    │   └── img_paths.txt          # 所有图片路径索引
    ├── output/                    # 输出文件（.gitignore 排除）
    │   ├── out_results.csv        # 分类结果
    │   ├── train_history.csv      # 训练历史指标
    │   ├── training_curves.pdf    # 论文级训练曲线（矢量图）
    │   └── *.png                  # 可视化图表
    ├── weights/
    │   └── weight_dog_cat.pt      # 训练好的模型权重（.gitignore 排除）
    └── src/
        ├── img_read.py            # 图片读取与标签标注
        ├── data_preprocess.py     # 数据预处理与增强
        ├── build_network.py       # 神经网络模型构建
        ├── train.py               # 模型训练脚本
        ├── train_and_detect.py    # 一站式训练+检测脚本
        ├── detect.py              # 模型推理检测脚本
        └── plot_results.py        # 论文级训练结果可视化
```

## 🚀 快速开始

### 环境要求

```bash
Python 3.8+
pip install torch torchvision opencv-python numpy matplotlib scikit-learn requests
```

### 1️⃣ 数据采集（可选）

```bash
python crawl_baidu_images.py
```

> 自动从百度图片搜索爬取猫狗照片各约 300 张，保存至 `images/cat/` 和 `images/dog/`。

### 2️⃣ 训练模型

**方式一：一站式训练 + 检测**

```bash
python dog_cat_classification/src/train_and_detect.py
```

> 自动完成：数据加载 → 预处理 → 8:1:1 划分 → 模型训练 → 测试评估 → 全量检测 → CSV 结果输出

**方式二：分步执行**

```bash
python dog_cat_classification/src/train.py       # 仅训练
python dog_cat_classification/src/detect.py       # 仅检测
```

### 3️⃣ 生成论文级可视化

```bash
python dog_cat_classification/src/plot_results.py
```

> 生成三面板训练曲线图（损失/准确率/耗时），自动保存为 PDF（矢量）和 PNG（300 DPI）。

## 🧠 模型架构

| 模型           | 说明                                 | 参数量 |
| -------------- | ------------------------------------ | ------ |
| **Custom CNN** | 轻量级卷积神经网络（5 Conv + 3 FC）  | ~2.3M  |
| **ResNet18**   | 预训练残差网络（迁移学习，部分冻结） | ~11.3M |

训练策略：
- 数据增强：随机裁剪、翻转、旋转、色彩抖动
- 优化器：AdamW（权重衰减 1e-4）
- 学习率调度：CosineAnnealingLR
- 早停：保存最佳验证准确率模型

## 📊 实验结果

| 指标             | 值          |
| ---------------- | ----------- |
| 最佳验证准确率   | **100%**    |
| 测试集准确率     | **96.67%**  |
| 训练总耗时       | ~113s (GPU) |
| 推理速度         | ~16.85ms/张 |
| 总准确率 (600张) | **96.67%**  |

## 📈 可视化输出

运行 `plot_results.py` 后生成：

| 文件                           | 内容                                                   |
| ------------------------------ | ------------------------------------------------------ |
| `training_curves.pdf`          | (a) 训练/验证损失曲线 (b) 准确率曲线 (c) 每 epoch 耗时 |
| `training_curves.png`          | 同上（300 DPI 位图）                                   |
| `performance_summary.png`      | 性能指标汇总表                                         |
| `inference_time_histogram.png` | 推理时间分布直方图                                     |

## 📁 项目文档

学习报告框架：[`plans/python_learning_report_framework.md`](plans/python_learning_report_framework.md)

涵盖以下技术要点：
- HTTP 请求与 JSON 解析
- 多线程并发爬虫
- OpenCV 图像处理（翻转、缩放、颜色转换）
- PyTorch Dataset/DataLoader 流水线
- 迁移学习（ResNet18 微调）
- 数据增强与正则化
- 模型评估与结果分析

## 📄 License

MIT License
