"""Device selection and evaluation on a data loader."""
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from values import ID2GROUP


def get_device():
    """自动选择计算设备：优先 Apple MPS，其次 CUDA，最后 CPU。"""
    if torch.backends.mps.is_available():       # Apple 芯片的 GPU 后端
        return torch.device("mps")
    if torch.cuda.is_available():               # NVIDIA GPU
        return torch.device("cuda")
    return torch.device("cpu")                  # 兜底用 CPU


@torch.no_grad()                                 # 评测不需要梯度
def evaluate(model, loader, device):
    """在给定 DataLoader 上评测，返回指标字典 + 预测 + 金标签。"""
    model.eval()                                 # 切到评测模式（关 dropout）
    preds, golds = [], []                        # 收集预测与真值
    for batch in loader:                         # 遍历每个 batch
        logits = model(batch["input_ids"].to(device),       # 前向得到 logits
                       batch["attention_mask"].to(device))
        preds.append(logits.argmax(-1).cpu())    # 取 argmax 作为预测类别
        golds.append(batch["labels"])            # 收集金标签
    preds = torch.cat(preds).numpy()             # 拼接成 numpy 数组
    golds = torch.cat(golds).numpy()
    macro_f1 = f1_score(golds, preds, average="macro", zero_division=0)  # 主指标：宏 F1
    acc = accuracy_score(golds, preds)           # 准确率
    p = precision_score(golds, preds, average="macro", zero_division=0)  # 宏精确率
    r = recall_score(golds, preds, average="macro", zero_division=0)     # 宏召回率
    # 高阶组准确率：预测是否至少落在正确的"大组"里（用于诊断组内/跨组错误）
    grp = np.mean([ID2GROUP[int(a)] == ID2GROUP[int(b)]
                   for a, b in zip(preds, golds)])
    return {"macro_f1": macro_f1, "acc": acc, "macro_p": p, "macro_r": r,
            "group_acc": grp}, preds, golds
