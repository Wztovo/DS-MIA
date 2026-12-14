import pandas as pd
import numpy as np
from pathlib import Path

def calculate_metrics(in_path: str, model: str, dataset: str):
    """
    计算每种方法的准确率和评估指标
    """

    # 读入数据
    df = pd.read_csv(in_path)
    score_cols = df.columns[2:7]                 # 5 个分数列
    S = df[score_cols].to_numpy(dtype=float)     # (N, 5)
    S = np.nan_to_num(S, nan=0.0, posinf=0.0, neginf=0.0)
    y = df.iloc[:, 1].to_numpy(dtype=int)        # 真实标签 (N,)

    # 行内最大值与其索引
    p_max   = S.max(axis=1)
    top1_ix = S.argmax(axis=1)

    # === 生成“所有可能”的阈值候选 ===
    uniq = np.unique(p_max)
    candidates = np.concatenate([
        [np.nextafter(uniq.min() if uniq.size else 0.0, -np.inf)],   # 比最小值更小
        uniq,                                                        # 恰好等于各 p_max
        np.nextafter(uniq, np.inf),                                  # 刚大于各 p_max
        [np.nextafter(uniq.max() if uniq.size else 1.0, np.inf)],    # 比最大值更大
    ])

    best_acc = -1.0
    best_t   = None
    best_pred = None

    for t in candidates:
        # 非成员条件：该样本 5 个分数都 < t <=> p_max < t
        pred = np.where(p_max < t, 5, top1_ix)
        acc = (pred == y).mean()
        # 并列时取更小的 t
        if acc > best_acc + 1e-12 or (np.isclose(acc, best_acc) and (best_t is None or t < best_t)):
            best_acc, best_t, best_pred = acc, t, pred

    # 输出最佳阈值和准确率
    print(in_path)
    print(f"最佳阈值 t = {best_t:.6f}, 全部样本准确率 = {best_acc:.4}")

    # ===== 新增：计算 Macro / Micro 的 Precision、Recall、F1 =====
    y_true = y.astype(int)
    y_pred = best_pred.astype(int)

    # 统一标签空间（防止有的类只出现在 y 或 pred 中）
    labels = np.unique(np.concatenate([y_true, y_pred]))
    lab2idx = {lab: i for i, lab in enumerate(labels)}
    yt = np.vectorize(lab2idx.get)(y_true)
    yp = np.vectorize(lab2idx.get)(y_pred)

    # 混淆矩阵
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    np.add.at(cm, (yt, yp), 1)

    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp

    # per-class
    prec_c = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec_c  = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1_c   = np.divide(2 * prec_c * rec_c, prec_c + rec_c,
                       out=np.zeros_like(tp), where=(prec_c + rec_c) > 0)

    # Macro
    macro_precision = float(prec_c.mean())
    macro_recall    = float(rec_c.mean())
    macro_f1        = float(f1_c.mean())

    # Micro（先汇总 TP/FP/FN 再算）
    TP = float(tp.sum()); FP = float(fp.sum()); FN = float(fn.sum())
    micro_precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    micro_recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    micro_f1        = (2 * micro_precision * micro_recall /
                       (micro_precision + micro_recall)) if (micro_precision + micro_recall) > 0 else 0.0
    print(f"Macro  Precision={macro_precision:.4},  F1={macro_f1:.4}")
    print(f"Macro  Recall={macro_recall:.4}")
    print(f"Micro  Precision={micro_precision:.4}, Recall={micro_recall:.4}, F1={micro_f1:.4}")
    # ===== 新增部分结束 =====


# 设置模型和数据集
model = 'alexnet'  # ResNet18
dataset = 'cifar100'  # cifar10, dermnet, cifar100

# 所有方法的路径
methods = [
    'loss based',
    'cosine attack',
    'grad diff',
    'grad norm',
    'lira',
    'lira_loss'
]

# 读取和计算每个方法的结果
for method in methods:
    in_path = f"./result/alexnet/cifar10/evaluate/{method}.csv"
    print(f"Processing method: {method}")
    calculate_metrics(in_path, model, dataset)
    print("=" * 50)
