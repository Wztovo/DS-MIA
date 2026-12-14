import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    roc_auc_score, roc_curve
)
from sklearn.preprocessing import label_binarize

def evaluate_multiclass_attack(npz_path,type,model,dataset,num_class):
    # === 1. 加载预测结果文件 ===
    data = np.load(npz_path)
    labels = data['arr_0']              # 真实标签：0~K 表示 K 个客户端，K 表示非成员
    pred_probs = data['arr_1']          # 模型输出的 softmax 概率 (N, K+1)

    # labels = data['targetY']  # 真实标签：0~K 表示 K 个客户端，K 表示非成员
    # pred_probs = data['pre_member_label']
    pred_classes = np.argmax(pred_probs, axis=1)  # 最终预测类别

    # === 2. 多分类评估指标 ===
    accuracy = accuracy_score(labels, pred_classes)  # Top-1 分类准确率
    macro_f1 = f1_score(labels, pred_classes, average='macro')  # 各类 F1 的平均

    conf_matrix = confusion_matrix(labels, pred_classes)  # 混淆矩阵（用于可视化）

    # === 新增：用完整标签空间的混淆矩阵计算 Macro/Micro 的 P/R/F1 ===
    # 不改变上面的 conf_matrix，用一个单独 cm_full 做计算，确保维度为 (K+1, K+1)
    cm_full = confusion_matrix(labels, pred_classes, labels=np.arange(num_class + 1))
    tp = np.diag(cm_full).astype(float)
    fp = cm_full.sum(axis=0) - tp
    fn = cm_full.sum(axis=1) - tp

    # per-class precision/recall/f1
    prec_c = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec_c  = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1_c   = np.divide(2 * prec_c * rec_c, prec_c + rec_c,
                       out=np.zeros_like(tp), where=(prec_c + rec_c) > 0)

    # Macro（简单平均）
    macro_precision = float(prec_c.mean())
    macro_recall    = float(rec_c.mean())
    # macro_f1 已在上面通过 sklearn 计算；也可对比：float(f1_c.mean())

    # Micro（先汇总 TP/FP/FN 再计算）
    TP = float(tp.sum()); FP = float(fp.sum()); FN = float(fn.sum())
    micro_precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    micro_recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    micro_f1        = (2 * micro_precision * micro_recall /
                       (micro_precision + micro_recall)) if (micro_precision + micro_recall) > 0 else 0.0
    # === 新增结束 ===

    # 多分类 AUC 指标（需要 one-hot 标签）
    labels_bin = label_binarize(labels, classes=list(range(num_class+1)))
    macro_auc = roc_auc_score(labels_bin, pred_probs, average='macro', multi_class='ovr')
    micro_auc = roc_auc_score(labels_bin, pred_probs, average='micro', multi_class='ovr')


    # === 6. 打印与展示结果 ===
    print("=== 多分类攻击指标 ===")
    print("=== Macro ===")
    print(f"Accuracy: {accuracy*100:.2f}%")
    print(f"Precision: {macro_precision:.4f}, Recall(Macro): {macro_recall:.4f}")
    print(f"F1: {macro_f1:.4f}")
    print("=== Micro ===")
    print(f"Precision: {micro_precision:.4f}, Recall: {micro_recall:.4f}, F1: {micro_f1:.4f}")
    xticklabels = [f"Client{i+1}" for i in range(num_class)] + ["Non-member"]
    plt.figure(figsize=(6, 6), dpi=600)
    plt.rcParams.update({
        'font.size': 16,  # 全局字体大小
        'axes.titlesize': 16,  # 标题字体
        'axes.labelsize': 16,  # 坐标轴标签字体
        'xtick.labelsize': 14,  # x轴刻度字体
        'ytick.labelsize': 14,  # y轴刻度字体
        'legend.fontsize': 18,  # 图例字体
        'legend.title_fontsize': 16,  # 图例标题字体
    })

    # 自定义：小值=浅绿色，大值=亮蓝色
    colors = ["#c8edd0",  # very light green
              "#c8e6c9",  # light green
              "#64b5f6",  # light blue
              "#1f77b4"]  # deep blue
    custom_cmap = LinearSegmentedColormap.from_list("green_blue", colors)
    ax = sns.heatmap(conf_matrix, annot=True, fmt="d", cmap=custom_cmap,cbar=False,   # 使用自定义色系, cbar=False,
                xticklabels=xticklabels,
                yticklabels=xticklabels)
    #plt.xlabel("Predicted Label")
    #plt.ylabel("True Label")
    ax.set_xticklabels(xticklabels, rotation=30, ha='right', fontsize=16)
    ax.set_yticklabels(xticklabels, rotation=300, ha='right', fontsize=16)
    #plt.title("Confusion Matrix")
    plt.tight_layout()
    if type=='png':
        plt.savefig(f"./draw_fig/fig/PNG/Confusion_Matrix/{dataset}_{model}.png", format='png', bbox_inches='tight',transparent=True)
        #plt.savefig(f"./draw_fig/fig/PNG/Confusion_Matrix/del_client.png", format='png', bbox_inches='tight')
    else:
        plt.savefig(f"./draw_fig/fig/PDF/Confusion_Matrix/{dataset}_{model}.pdf", format='pdf', bbox_inches='tight',transparent=True)
        #plt.savefig(f"./draw_fig/fig/PDF/Confusion_Matrix/del_client.pdf", format='PDF', bbox_inches='tight')
    plt.show()
    return

def main():
    client_num=5#10
    dataset='cifar100'#cifar10,dermnet,cifar100
    model='ResNet18'#ResNet18 alexnet
    evaluate_multiclass_attack(f"./result/{model}/{dataset}/{client_num+1}_rnnAttention.npz","png",model,dataset,num_class=client_num)
    #evaluate_multiclass_attack(f"./result/{model}/{dataset}/{client_num+1}_rnnAttention.npz","pdf",model,dataset,num_class=client_num)
    # 删除全局和局部分析
    # evaluate_multiclass_attack(f"./result/ablation study/metric_del/del_client_loss/{client_num + 1}_rnnAttention.npz", "png", model, dataset,
    #                            num_class=client_num)


if __name__ == '__main__':
    main()