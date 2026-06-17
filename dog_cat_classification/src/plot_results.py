"""
plot_results.py - 论文级训练结果可视化
生成三合一图表：损失曲线 + 准确率曲线 + 训练耗时统计

用法:
    python plot_results.py                          # 使用最新训练历史绘图
    python plot_results.py --history ../output/train_history.csv  # 指定历史文件
    python plot_results.py --output ../output/figures               # 指定输出目录

输出:
    - training_curves.pdf        # 矢量图（论文发表用）
    - training_curves.png        # 位图（300 DPI）
    - confusion_matrix.png       # 混淆矩阵（如 out_results.csv 含真实标签）
"""

import os
import sys
import csv
import argparse
import numpy as np

# 设置 matplotlib 后端为 Agg（无头模式，兼容服务器环境）
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.ticker import MaxNLocator

# ==================== 论文级样式配置 ====================

# ==================== 字体配置（支持中英文混排） ====================
# 英文字体用 Times New Roman（学术规范），中文字体用 SimSun（宋体）
# 通过指定 fallback 字体列表实现中英文自动切换
rcParams['font.family'] = 'serif'
rcParams['font.serif'] = ['SimSun', 'Times New Roman', 'DejaVu Serif']
rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False
rcParams['mathtext.fontset'] = 'stix'  # 数学符号与 Times 匹配

# 字号配置（论文通常使用 8-10pt）
rcParams['font.size'] = 10
rcParams['axes.labelsize'] = 11
rcParams['axes.titlesize'] = 12
rcParams['xtick.labelsize'] = 9
rcParams['ytick.labelsize'] = 9
rcParams['legend.fontsize'] = 9
rcParams['figure.dpi'] = 150
rcParams['savefig.dpi'] = 300
rcParams['savefig.bbox'] = 'tight'

# 线条与颜色
rcParams['lines.linewidth'] = 1.8
rcParams['lines.markersize'] = 5
rcParams['axes.linewidth'] = 1.0
rcParams['xtick.major.width'] = 0.8
rcParams['ytick.major.width'] = 0.8

# 论文级配色方案（Nature 风格）
COLOR_TRAIN = '#3B7DD8'      # 蓝色 - 训练
COLOR_VAL = '#E85D3A'        # 橙红 - 验证
COLOR_TEST = '#2CA02C'       # 绿色 - 测试
COLOR_TIME = '#6B5B95'       # 紫色 - 时间
COLOR_BEST_MARKER = '#D62728'  # 红色 - 最佳点标记
COLOR_GRID = '#E0E0E0'       # 浅灰色网格


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='论文级训练结果可视化')
    base_dir = os.path.dirname(os.path.abspath(__file__))
    default_history = os.path.join(base_dir, '..', 'output', 'train_history.csv')
    default_output = os.path.join(base_dir, '..', 'output')
    default_csv = os.path.join(base_dir, '..', 'output', 'out_results.csv')

    parser.add_argument('--history', type=str, default=default_history,
                        help=f'训练历史 CSV 路径（默认: {default_history}）')
    parser.add_argument('--output', type=str, default=default_output,
                        help=f'图表输出目录（默认: {default_output}）')
    parser.add_argument('--results', type=str, default=default_csv,
                        help=f'检测结果 CSV 路径（用于混淆矩阵，默认: {default_csv}）')
    parser.add_argument('--no-confusion', action='store_true',
                        help='跳过混淆矩阵生成')
    return parser.parse_args()


def load_training_history(history_path):
    """
    加载训练历史 CSV

    CSV 格式:
        epoch,train_loss,val_loss,val_acc,epoch_time_s
        test_accuracy,<value>
        total_time_s,<value>

    返回:
        dict: {
            'epochs': [...], 'train_loss': [...], 'val_loss': [...],
            'val_acc': [...], 'epoch_time': [...],
            'test_acc': float or None, 'total_time_s': float or None
        }
    """
    if not os.path.exists(history_path):
        raise FileNotFoundError(
            f"训练历史文件不存在: {history_path}\n"
            f"请先运行 train_and_detect.py 生成训练数据。"
        )

    data = {
        'epochs': [], 'train_loss': [], 'val_loss': [],
        'val_acc': [], 'epoch_time': [],
        'test_acc': None, 'total_time_s': None
    }

    with open(history_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            raise ValueError("历史文件为空")

        for row in reader:
            if not row:
                continue
            key = row[0].strip()

            if key == 'test_accuracy':
                data['test_acc'] = float(row[1])
            elif key == 'total_time_s':
                data['total_time_s'] = float(row[1])
            elif key == 'epoch' or key.isdigit():
                # 向前兼容：跳过表头行
                pass
            else:
                try:
                    data['epochs'].append(int(float(row[0])))
                    data['train_loss'].append(float(row[1]))
                    data['val_loss'].append(float(row[2]))
                    data['val_acc'].append(float(row[3]))
                    data['epoch_time'].append(float(row[4]))
                except (IndexError, ValueError) as e:
                    print(f"  警告: 跳过无效行 {row}: {e}")

    if not data['epochs']:
        # 如果第一行是数据而非表头
        data = {'epochs': [], 'train_loss': [], 'val_loss': [],
                'val_acc': [], 'epoch_time': [],
                'test_acc': None, 'total_time_s': None}
        with open(history_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or len(row) < 5:
                    continue
                try:
                    epoch = int(float(row[0]))
                    data['epochs'].append(epoch)
                    data['train_loss'].append(float(row[1]))
                    data['val_loss'].append(float(row[2]))
                    data['val_acc'].append(float(row[3]))
                    data['epoch_time'].append(float(row[4]))
                except (ValueError, IndexError):
                    if len(row) >= 2:
                        if row[0].strip() == 'test_accuracy':
                            data['test_acc'] = float(row[1])
                        elif row[0].strip() == 'total_time_s':
                            data['total_time_s'] = float(row[1])

    print(f"  加载训练历史: {len(data['epochs'])} epochs")
    if data['test_acc'] is not None:
        print(f"  测试准确率: {data['test_acc']:.4f}")
    if data['total_time_s'] is not None:
        print(f"  总训练耗时: {data['total_time_s']:.1f}s")

    return data


def load_inference_results(results_path):
    """
    加载推理结果（用于混淆矩阵）
    注意: 当前 out_results.csv 不包含真实标签，
          此函数预留接口供后续扩展
    """
    if not os.path.exists(results_path):
        return None

    preds, times = [], []
    with open(results_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader, None)  # 跳过表头
        for row in reader:
            if len(row) >= 2:
                preds.append(int(row[0]))
                times.append(float(row[1]))

    return {'preds': np.array(preds), 'times': np.array(times)}


def plot_training_curves(data, output_dir):
    """
    生成论文级三面板训练曲线图

    布局:
        上: Loss 曲线（训练 + 验证）
        中: Accuracy 曲线（验证） + 最佳点标注
        下: 每 epoch 训练耗时（柱状图）

    保存:
        - training_curves.pdf (矢量)
        - training_curves.png (300 DPI)
    """
    epochs = np.array(data['epochs'])
    train_loss = np.array(data['train_loss'])
    val_loss = np.array(data['val_loss'])
    val_acc = np.array(data['val_acc'])
    epoch_time = np.array(data['epoch_time'])

    # 找到最佳验证准确率对应的 epoch
    best_idx = np.argmax(val_acc)
    best_epoch = epochs[best_idx]
    best_val_acc = val_acc[best_idx]

    # 创建三面板图 (3 rows, 1 col)
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(7.0, 8.5),
        sharex=True,
        gridspec_kw={'height_ratios': [1.2, 1.2, 1.0], 'hspace': 0.25}
    )

    # ========== 面板 1: Loss 曲线 ==========
    ax1.plot(epochs, train_loss, color=COLOR_TRAIN, marker='o',
             linestyle='-', label='训练损失 (Training Loss)',
             markersize=4, linewidth=1.8, markerfacecolor='white',
             markeredgewidth=1.2, markeredgecolor=COLOR_TRAIN)
    ax1.plot(epochs, val_loss, color=COLOR_VAL, marker='s',
             linestyle='-', label='验证损失 (Validation Loss)',
             markersize=4, linewidth=1.8, markerfacecolor='white',
             markeredgewidth=1.2, markeredgecolor=COLOR_VAL)

    # 标注最佳验证损失点
    best_loss_idx = np.argmin(val_loss)
    ax1.annotate(f'最佳: {val_loss[best_loss_idx]:.4f}',
                 xy=(epochs[best_loss_idx], val_loss[best_loss_idx]),
                 xytext=(epochs[best_loss_idx] + 0.5, val_loss[best_loss_idx] + 0.05),
                 fontsize=8, color=COLOR_VAL,
                 arrowprops=dict(arrowstyle='->', color=COLOR_VAL, lw=0.8),
                 bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                           edgecolor=COLOR_VAL, alpha=0.8))

    ax1.set_ylabel('损失 (Loss)', fontweight='bold')
    ax1.set_title('(a) 训练与验证损失曲线', fontweight='bold', loc='left')
    ax1.legend(loc='upper right', frameon=True, fancybox=False,
               framealpha=0.9, edgecolor='#CCCCCC')
    ax1.grid(True, linestyle='--', alpha=0.4, color=COLOR_GRID)
    ax1.set_xlim(epochs[0] - 0.3, epochs[-1] + 0.3)
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

    # ========== 面板 2: Accuracy 曲线 ==========
    ax2.plot(epochs, val_acc, color=COLOR_VAL, marker='s',
             linestyle='-', label='验证准确率 (Validation Accuracy)',
             markersize=4, linewidth=1.8, markerfacecolor='white',
             markeredgewidth=1.2, markeredgecolor=COLOR_VAL)

    # 标注最佳验证准确率
    ax2.scatter([best_epoch], [best_val_acc], color=COLOR_BEST_MARKER,
                s=120, zorder=5, marker='*',
                label=f'最佳: epoch {best_epoch} (准确率={best_val_acc:.4f})')

    # 添加数据标签
    ax2.annotate(f'{best_val_acc:.4f}',
                 xy=(best_epoch, best_val_acc),
                 xytext=(best_epoch + 0.8, best_val_acc - 0.03),
                 fontsize=9, color=COLOR_BEST_MARKER, fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color=COLOR_BEST_MARKER, lw=1.0),
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFF5F5',
                           edgecolor=COLOR_BEST_MARKER, alpha=0.9))

    # 添加测试准确率参考线
    if data['test_acc'] is not None:
        ax2.axhline(y=data['test_acc'], color=COLOR_TEST, linestyle='--',
                    linewidth=1.2, alpha=0.7,
                    label=f'测试集准确率: {data["test_acc"]:.4f}')

    ax2.set_ylabel('准确率 (Accuracy)', fontweight='bold')
    ax2.set_title('(b) 验证准确率曲线', fontweight='bold', loc='left')
    ax2.legend(loc='lower right', frameon=True, fancybox=False,
               framealpha=0.9, edgecolor='#CCCCCC')
    ax2.grid(True, linestyle='--', alpha=0.4, color=COLOR_GRID)
    ax2.set_ylim(min(0.5, min(val_acc) - 0.05), min(1.0, max(val_acc) + 0.05))
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))

    # ========== 面板 3: 训练耗时 ==========
    bars = ax3.bar(epochs, epoch_time, width=0.5, color=COLOR_TIME,
                   alpha=0.85, edgecolor='white', linewidth=0.5,
                   label='每 Epoch 耗时')

    # 在每个柱上标注时间值
    for bar, t in zip(bars, epoch_time):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                 f'{t:.1f}s', ha='center', va='bottom', fontsize=7,
                 color='#555555', fontweight='normal')

    # 标注总耗时
    if data['total_time_s'] is not None:
        total_min = data['total_time_s'] / 60
        ax3.text(0.98, 0.95, f'总耗时: {data["total_time_s"]:.1f}s ({total_min:.2f} min)',
                 transform=ax3.transAxes, ha='right', va='top',
                 fontsize=9, color=COLOR_TIME, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='#F5F0FF',
                           edgecolor=COLOR_TIME, alpha=0.9))

    ax3.set_xlabel('训练轮次 (Epoch)', fontweight='bold')
    ax3.set_ylabel('耗时 (秒)', fontweight='bold')
    ax3.set_title('(c) 每 Epoch 训练耗时', fontweight='bold', loc='left')
    ax3.legend(loc='upper left', frameon=True, fancybox=False,
               framealpha=0.9, edgecolor='#CCCCCC')
    ax3.grid(True, linestyle='--', alpha=0.4, color=COLOR_GRID, axis='y')
    ax3.xaxis.set_major_locator(MaxNLocator(integer=True))

    # 设置 x 轴刻度为整数 epoch
    ax3.set_xticks(epochs)

    # 整体标题
    suptitle = '模型训练过程分析'
    if data['test_acc'] is not None:
        suptitle += f' | 测试准确率: {data["test_acc"]*100:.2f}%'
    if data['total_time_s'] is not None:
        suptitle += f' | 总耗时: {data["total_time_s"]:.0f}s'
    fig.suptitle(suptitle, fontsize=13, fontweight='bold', y=1.01)

    # 保存
    os.makedirs(output_dir, exist_ok=True)
    pdf_path = os.path.join(output_dir, 'training_curves.pdf')
    png_path = os.path.join(output_dir, 'training_curves.png')

    fig.savefig(pdf_path, dpi=300, bbox_inches='tight',
                metadata={'Creator': 'plot_results.py',
                          'Title': 'CatDog Classification Training Curves'})
    fig.savefig(png_path, dpi=300, bbox_inches='tight')

    plt.close(fig)
    print(f"\n  训练曲线已保存:")
    print(f"    PDF: {pdf_path}")
    print(f"    PNG: {png_path}")

    return pdf_path, png_path


def plot_performance_summary(data, output_dir):
    """
    生成性能指标汇总表（图片形式）
    显示: 最佳验证准确率, 测试准确率, 总耗时, 每 epoch 平均耗时
    """
    fig, ax = plt.subplots(figsize=(5.5, 2.5))
    ax.axis('off')

    # 构建表格数据
    epochs = len(data['epochs'])
    best_val_acc = max(data['val_acc'])
    avg_epoch_time = np.mean(data['epoch_time'])

    table_data = [
        ['指标', '值', '说明'],
        ['训练总轮数', str(epochs), '-'],
        ['最佳验证准确率', f'{best_val_acc:.4f} ({best_val_acc*100:.2f}%)',
         f'Epoch {np.argmax(data["val_acc"]) + 1}'],
        ['测试集准确率',
         f'{data["test_acc"]:.4f} ({data["test_acc"]*100:.2f}%)' if data['test_acc'] else 'N/A',
         '独立测试集评估'],
        ['总训练耗时',
         f'{data["total_time_s"]:.1f}s ({data["total_time_s"]/60:.2f}min)' if data['total_time_s'] else 'N/A',
         '-'],
        ['每 Epoch 平均耗时', f'{avg_epoch_time:.1f}s', '-'],
        ['模型类型', 'Custom CNN / ResNet18', '自动选择'],
    ]

    table = ax.table(cellText=table_data[1:], colLabels=table_data[0],
                     cellLoc='center', loc='center',
                     colWidths=[0.20, 0.35, 0.30])

    # 样式
    table.auto_set_font_size(False)
    table.set_fontsize(9)

    for i in range(len(table_data)):
        for j in range(3):
            cell = table[i, j]
            cell.set_edgecolor('#CCCCCC')
            cell.set_linewidth(0.5)
            if i == 0:
                cell.set_text_props(fontweight='bold', color='white')
                cell.set_facecolor('#2C3E50')
            elif i % 2 == 0:
                cell.set_facecolor('#F5F5F5')
            else:
                cell.set_facecolor('white')

    ax.set_title('模型性能汇总', fontsize=13, fontweight='bold', pad=15)

    png_path = os.path.join(output_dir, 'performance_summary.png')
    fig.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  性能汇总表: {png_path}")


def plot_inference_time_histogram(results_path, output_dir):
    """
    生成推理时间直方图
    基于 out_results.csv 中的 time_ms 列
    """
    if not os.path.exists(results_path):
        return

    times = []
    with open(results_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) >= 2:
                try:
                    times.append(float(row[1]))
                except ValueError:
                    continue

    if not times:
        return

    times = np.array(times)

    fig, ax = plt.subplots(figsize=(5.5, 3.5))

    bins = max(10, int(np.sqrt(len(times))))
    ax.hist(times, bins=bins, color=COLOR_TIME, alpha=0.75,
            edgecolor='white', linewidth=0.5, density=True)

    # 统计信息
    mean_t = np.mean(times)
    std_t = np.std(times)
    ax.axvline(mean_t, color=COLOR_BEST_MARKER, linestyle='--',
               linewidth=1.5, label=f'均值: {mean_t:.1f}ms')
    ax.axvline(mean_t + std_t, color=COLOR_BEST_MARKER, linestyle=':',
               linewidth=1.0, alpha=0.6, label=f'±1σ: {std_t:.1f}ms')
    ax.axvline(mean_t - std_t, color=COLOR_BEST_MARKER, linestyle=':',
               linewidth=1.0, alpha=0.6)

    ax.set_xlabel('推理时间 (ms)', fontweight='bold')
    ax.set_ylabel('概率密度', fontweight='bold')
    ax.set_title('单张图片推理时间分布', fontweight='bold')
    ax.legend(loc='upper right', frameon=True, fancybox=False)
    ax.grid(True, linestyle='--', alpha=0.3, color=COLOR_GRID)

    png_path = os.path.join(output_dir, 'inference_time_histogram.png')
    fig.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  推理时间直方图: {png_path}")


def main():
    args = parse_args()

    print("=" * 60)
    print("论文级训练结果可视化")
    print("=" * 60)

    # 1. 加载训练历史
    print("\n[1/3] 加载训练数据...")
    try:
        data = load_training_history(args.history)
    except FileNotFoundError as e:
        print(f"  [错误] {e}")
        sys.exit(1)
    except Exception as e:
        print(f"  [错误] 读取训练历史失败: {e}")
        sys.exit(1)

    # 2. 生成训练曲线
    print("\n[2/3] 生成训练曲线...")
    output_dir = args.output
    os.makedirs(output_dir, exist_ok=True)
    plot_training_curves(data, output_dir)

    # 3. 生成附加图表
    print("\n[3/3] 生成附加分析图表...")
    plot_performance_summary(data, output_dir)
    plot_inference_time_histogram(args.results, output_dir)

    print("\n" + "=" * 60)
    print("所有图表生成完成！")
    print(f"输出目录: {os.path.abspath(output_dir)}")
    print("=" * 60)


if __name__ == '__main__':
    main()
