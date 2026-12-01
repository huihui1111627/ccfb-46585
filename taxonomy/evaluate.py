"""同口径模型评测。

所有模型都在*同一套测试图片*、*同一套新类目下标*上输出概率,
统一转成预测下标后计算: 准确率、宏/微 F1、逐类 precision/recall/F1/支持数。

分组口径:
  split  一拆多产生的新类 (旧标注里分不出来的那些)
  merge  多合一产生的新类
  other  一对一/改名/挪位置的新类
另外提供 drop_splits 对照: 直接不参与拆分大类相关类别的预测与统计,
模拟业务上"把拆不开的类整个丢掉不用"的做法。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .taxonomy import CARD_1N, CARD_N1, MappingResult


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray,
                     n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                      n_classes: int) -> Dict[str, np.ndarray]:
    """逐类 precision / recall / f1 / support, 零支持类返回 nan。"""
    cm = confusion_counts(y_true, y_pred, n_classes)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    support = cm.sum(axis=1).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        recall = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
        f1 = np.where(precision + recall > 0,
                      2 * precision * recall / (precision + recall), np.nan)
    return {"precision": precision, "recall": recall, "f1": f1,
            "support": support, "tp": tp}


def aggregate(y_true: np.ndarray, y_pred: np.ndarray,
              n_classes: int) -> Dict[str, float]:
    m = per_class_metrics(y_true, y_pred, n_classes)
    supported = m["support"] > 0
    accuracy = float((y_true == y_pred).mean())
    macro_f1 = float(np.nanmean(m["f1"][supported]))
    total_tp = float(m["tp"].sum())
    micro_f1 = float((y_true == y_pred).mean())  # 单标签多类下 micro-F1 == accuracy
    macro_recall = float(np.nanmean(m["recall"][supported]))
    macro_precision = float(np.nanmean(m["precision"][supported]))
    return {"accuracy": accuracy, "macro_f1": macro_f1,
            "micro_f1": micro_f1, "macro_precision": macro_precision,
            "macro_recall": macro_recall, "total_tp": total_tp,
            "n_test": int(len(y_true))}


def class_groups(mapping: MappingResult,
                 new_ids: Sequence[str]) -> Dict[str, List[int]]:
    """按产生关系给新类分组, 返回组名 -> 新类下标列表。"""
    new_index = {nw: i for i, nw in enumerate(new_ids)}
    groups: Dict[str, List[int]] = {"split": [], "merge": [], "other": []}
    seen = set()
    for m in mapping.mappings.values():
        if m.cardinality == CARD_1N:
            grp = "split"
        elif m.cardinality == CARD_N1:
            grp = "merge"
        else:
            grp = "other"
        for nw in m.new_ids:
            ni = new_index[nw]
            if ni not in seen:
                groups[grp].append(ni)
                seen.add(ni)
    for k in groups:
        groups[k] = sorted(groups[k])
    return groups


def evaluate(proba: np.ndarray, y_true: np.ndarray,
             mapping: MappingResult, new_ids: Sequence[str]
             ) -> dict:
    """完整评测: 总体 + 分组 + 逐类 + 丢弃拆分对照。"""
    n_classes = len(new_ids)
    y_pred = proba.argmax(axis=1)
    overall = aggregate(y_true, y_pred, n_classes)
    pc = per_class_metrics(y_true, y_pred, n_classes)
    groups = class_groups(mapping, new_ids)

    group_metrics = {}
    for gname, idxs in groups.items():
        if not idxs:
            continue
        mask = np.isin(y_true, idxs)
        if mask.sum() == 0:
            continue
        group_metrics[gname] = aggregate(y_true[mask], y_pred[mask], n_classes)
        group_metrics[gname]["n_classes"] = len(idxs)

    # ---- 丢弃拆分大类的对照口径 ----
    split_idx = np.array(groups["split"], dtype=np.int64)
    keep_mask = ~np.isin(y_true, split_idx)
    y_true_keep = y_true[keep_mask]
    # 模拟"拆分大类不做": 测试样本只保留非拆分新类, 预测概率里拆掉拆分列后重归一化
    proba_keep = proba[keep_mask].copy()
    proba_keep[:, split_idx] = -np.inf
    y_pred_keep = proba_keep.argmax(axis=1)
    drop = aggregate(y_true_keep, y_pred_keep, n_classes)
    coverage = float(keep_mask.mean())
    # 同口径折算: 丢掉的样本按错误计, 得到"全量测试集上的有效准确率"
    effective_accuracy = accuracy_with_coverage(drop["accuracy"], coverage)

    per_class = []
    for i, nw in enumerate(new_ids):
        per_class.append({
            "new_id": nw,
            "precision": _safe(pc["precision"][i]),
            "recall": _safe(pc["recall"][i]),
            "f1": _safe(pc["f1"][i]),
            "support": int(pc["support"][i]),
        })

    return {
        "overall": overall,
        "groups": group_metrics,
        "per_class": per_class,
        "drop_splits": {
            "kept_accuracy": drop["accuracy"],
            "kept_macro_f1": drop["macro_f1"],
            "coverage": coverage,
            "dropped_n_classes": len(split_idx),
            "effective_accuracy": effective_accuracy,
        },
    }


def accuracy_with_coverage(kept_accuracy: float, coverage: float) -> float:
    """把"只在保留子集上算的准确率"折算回全量口径 (丢弃样本算错)。"""
    return kept_accuracy * coverage


def _safe(v: float) -> Optional[float]:
    return None if np.isnan(v) else float(v)
