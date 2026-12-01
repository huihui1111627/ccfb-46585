"""历史标注转换与一拆多半自动归类。

转换分两条路径:
  * 确定型关系 (1:1 / 改名 / 挪位置 / 多合一): 旧类唯一决定新类,
    置信度 1.0, 不进人工队列;
  * 一拆多 (1:n): 旧类只能确定到"家族", 具体子类由 SplitResolver 判断。
    SplitResolver 只用*人工重标过的*拆分家族图片训练, 特征为
    图片特征 + 离散属性 one-hot + 旧模型在该家族子类上的后验概率,
    按 softmax 概率给出归类和把握; 把握低于阈值的图片不强行自动归类,
    进入人工复核队列。

另外提供 project_old_proba(): 把旧模型的旧类目概率换算成新类目概率,
使新旧模型可以在同一套新类目测试集上同口径比较。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .classifier import SoftmaxClassifier
from .taxonomy import CARD_11, CARD_1N, CARD_N1, MappingResult

REVIEW_THRESHOLD = 0.85


# --------------------------------------------------------------------------- 工具
def one_hot_attrs(attrs: np.ndarray, arity: int) -> np.ndarray:
    """(n, n_attr) 整数属性 -> (n, n_attr*arity) one-hot。"""
    n, n_attr = attrs.shape
    out = np.zeros((n, n_attr * arity), dtype=np.float32)
    for a in range(n_attr):
        out[np.arange(n), a * arity + attrs[:, a]] = 1.0
    return out


# --------------------------------------------------------------------------- 拆分归类器
class SplitResolver:
    """逐拆分家族训练的 softmax 归类器 (人工重标数据驱动)。"""

    def __init__(self, mapping: MappingResult, old_ids: List[str],
                 new_ids: List[str], attr_arity: int,
                 feature_dim: int, threshold: float = REVIEW_THRESHOLD,
                 seed: int = 7):
        self.mapping = mapping
        self.old_index = {o: i for i, o in enumerate(old_ids)}
        self.new_index = {nw: i for i, nw in enumerate(new_ids)}
        self.attr_arity = attr_arity
        self.feature_dim = feature_dim
        self.threshold = threshold
        self.seed = seed
        self.clfs: Dict[str, SoftmaxClassifier] = {}
        self.input_dim: Optional[int] = None
        self.trained_families: List[str] = []
        self.fallback_families: List[str] = []

    def _build_x(self, features: np.ndarray, attrs_oh: np.ndarray,
                 old_proba: np.ndarray, old_oi: int) -> np.ndarray:
        # 旧模型概率只取该拆分家族对应旧类的那一列 (家族内图片的归属置信度)
        return np.concatenate(
            [features, attrs_oh, old_proba[:, old_oi:old_oi + 1]], axis=1)

    def fit(self, features: np.ndarray, attrs_oh: np.ndarray,
            old_proba: np.ndarray, human_new: np.ndarray,
            old_record: np.ndarray) -> "SplitResolver":
        """用人人工重标过的拆分家族图片训练每个家族一个 softmax。"""
        self.input_dim = features.shape[1] + attrs_oh.shape[1] + 1
        human_mask = human_new >= 0
        for old_id, m in self.mapping.mappings.items():
            if m.cardinality != CARD_1N:
                continue
            oi = self.old_index[old_id]
            sub_new_idx = [self.new_index[nw] for nw in m.new_ids]
            fam_mask = human_mask & (old_record == oi)
            # 人工重标本身带少量噪声, 可能标到家族外, 训练时剔除这些行
            fam_mask = fam_mask & np.isin(human_new, sub_new_idx)
            # 每个子类至少需要 2 个训练样本, 否则该家族整体留给人工
            y_human = human_new[fam_mask]
            present = set(np.unique(y_human).tolist())
            if len(present) < len(sub_new_idx) or fam_mask.sum() < 2 * len(sub_new_idx):
                self.fallback_families.append(old_id)
                continue
            x = self._build_x(features[fam_mask], attrs_oh[fam_mask],
                              old_proba[fam_mask], oi)
            # 家族内部局部下标 (0..k-1)
            global_to_local = {g: j for j, g in enumerate(sub_new_idx)}
            y_local = np.array([global_to_local[int(g)] for g in y_human],
                               dtype=np.int64)
            clf = SoftmaxClassifier(classes=m.new_ids,
                                    n_features=x.shape[1],
                                    l2=1e-4, seed=self.seed)
            clf.fit(x, y_local, epochs=15, batch_size=64, lr=0.2)
            self.clfs[old_id] = clf
            self.trained_families.append(old_id)
        return self

    def resolve_family(self, old_id: str, x: np.ndarray
                       ) -> Tuple[np.ndarray, np.ndarray]:
        """返回 (家族内局部预测下标, 置信度); 未训练家族返回 -1/0。"""
        if old_id not in self.clfs:
            return (np.full(x.shape[0], -1, dtype=np.int64),
                    np.zeros(x.shape[0], dtype=np.float64))
        proba = self.clfs[old_id].predict_proba(x)
        local_pred = proba.argmax(axis=1)
        conf = proba[np.arange(x.shape[0]), local_pred]
        return local_pred, conf


def attrs_width(n_attr: int, arity: int) -> int:
    """属性 one-hot 展开后的宽度。"""
    return n_attr * arity


# --------------------------------------------------------------------------- 转换结果
@dataclass
class ConversionResult:
    auto_label: np.ndarray      # (N,) 新类下标; 进人工队列的为 -1
    confidence: np.ndarray      # (N,) 每条标注的把握 (确定型=1.0)
    need_review: np.ndarray      # (N,) bool
    relation_of_image: np.ndarray  # (N,) 每张图所属关系类型编码
    per_class: List[dict]       # 每个新类的转换统计
    family_stats: List[dict]    # 每个拆分家族的统计
    review_rate: float
    n_review: int


def convert_labels(mapping: MappingResult, old_ids: List[str],
                   new_ids: List[str], dataset, old_proba: np.ndarray,
                   resolver: SplitResolver) -> ConversionResult:
    """执行全量历史标注转换。

    dataset 需提供 features / attrs / old_record / human_new / is_split_img。
    old_proba 为旧模型在全部图片上的旧类目概率 (N, n_old)。
    """
    n = dataset.features.shape[0]
    old_index = {o: i for i, o in enumerate(old_ids)}
    new_index = {nw: i for i, nw in enumerate(new_ids)}

    auto_label = np.full(n, -1, dtype=np.int32)
    confidence = np.zeros(n, dtype=np.float64)
    need_review = np.zeros(n, dtype=bool)
    rel_code = np.full(n, "", dtype=object)

    attrs_oh = one_hot_attrs(dataset.attrs, dataset.meta["attr_arity"])

    # 确定型关系: 直接查表
    deterministic_old: Dict[int, Tuple[int, str]] = {}
    for old_id, m in mapping.mappings.items():
        if m.cardinality in (CARD_11, CARD_N1):
            deterministic_old[old_index[old_id]] = (
                new_index[m.new_ids[0]], m.relation)

    det_mask = np.array(
        [int(dataset.old_record[i]) in deterministic_old for i in range(n)])
    for i in np.where(det_mask)[0]:
        new_idx, rel = deterministic_old[int(dataset.old_record[i])]
        auto_label[i] = new_idx
        confidence[i] = 1.0
        rel_code[i] = rel

    # 一拆多: 逐家族过 resolver
    family_stats: List[dict] = []
    for old_id, m in mapping.mappings.items():
        if m.cardinality != CARD_1N:
            continue
        oi = old_index[old_id]
        sub_new_idx = [new_index[nw] for nw in m.new_ids]
        fam_mask = dataset.old_record == oi
        n_fam = int(fam_mask.sum())
        if n_fam == 0:
            continue
        x = resolver._build_x(
            dataset.features[fam_mask], attrs_oh[fam_mask],
            old_proba[fam_mask], oi)
        local_pred, conf = resolver.resolve_family(old_id, x)

        fam_idx = np.where(fam_mask)[0]
        can_auto = (local_pred >= 0) & (conf >= resolver.threshold)
        for row, gi in enumerate(fam_idx):
            rel_code[gi] = "split"
            confidence[gi] = float(conf[row])
            if can_auto[row]:
                auto_label[gi] = sub_new_idx[int(local_pred[row])]
            else:
                need_review[gi] = True

        # 家族内逐子类统计 (自动部分)
        per_sub = []
        for j, nw in enumerate(m.new_ids):
            sub_mask = can_auto & (local_pred == j)
            per_sub.append({
                "new_id": nw,
                "n_auto": int(sub_mask.sum()),
                "mean_conf": float(conf[sub_mask].mean()) if sub_mask.any() else None,
            })
        family_stats.append({
            "old_id": old_id,
            "new_ids": m.new_ids,
            "n_total": n_fam,
            "n_auto": int(can_auto.sum()),
            "n_review": int((~can_auto).sum()),
            "review_rate": float((~can_auto).mean()),
            "mean_conf_all": float(conf.mean()),
            "mean_conf_auto": float(conf[can_auto].mean()) if can_auto.any() else None,
            "trained": old_id in resolver.clfs,
            "per_subclass": per_sub,
        })

    # 未被任何规则覆盖的旧标注 (理论上 warning 已报出) 也进人工队列
    mapped_old = {old_index[o] for o in mapping.mappings}
    covered = np.array([int(oi) in mapped_old for oi in dataset.old_record])
    uncovered = ~covered
    need_review[uncovered] = True

    # 每新类汇总 (人工队列按"可能归入该新类"归属: 拆分家族里的待审图片)
    review_candidates = np.zeros(len(new_ids), dtype=np.int64)
    for old_id, m in mapping.mappings.items():
        if m.cardinality != CARD_1N:
            continue
        oi = old_index[old_id]
        n_fam_review = int(need_review[dataset.old_record == oi].sum())
        for nw in m.new_ids:
            review_candidates[new_index[nw]] += n_fam_review

    n_review = int(need_review.sum())
    per_class = []
    for nw in new_ids:
        ni = new_index[nw]
        in_class = auto_label == ni
        per_class.append({
            "new_id": nw,
            "n_auto": int(in_class.sum()),
            "n_review_candidate": int(review_candidates[ni]),
            "mean_conf": float(confidence[in_class].mean()) if in_class.any() else None,
        })

    return ConversionResult(
        auto_label=auto_label, confidence=confidence, need_review=need_review,
        relation_of_image=rel_code, per_class=per_class,
        family_stats=family_stats,
        review_rate=float(n_review / n), n_review=n_review)


# --------------------------------------------------------------------------- 旧模型输出投影
def project_old_proba(old_proba: np.ndarray, mapping: MappingResult,
                      old_ids: List[str], new_ids: List[str]) -> np.ndarray:
    """把旧类目后验概率换算成新类目后验概率。

    规则 (按叶子映射基数):
      1:1 / n:1  旧类概率直接累加到目标新类;
      1:n        旧类对其各子类无信息, 概率在家族内均分给各个新子类。
    投影后逐行归一化, 得到与新模型输出同形状、同口径的概率分布。
    """
    old_index = {o: i for i, o in enumerate(old_ids)}
    new_index = {nw: i for i, nw in enumerate(new_ids)}
    out = np.zeros((old_proba.shape[0], len(new_ids)), dtype=np.float64)
    for old_id, m in mapping.mappings.items():
        if old_id not in old_index:
            continue   # 规则引用了当前概率表之外的类, 跳过
        oi = old_index[old_id]
        p = old_proba[:, oi]
        if m.cardinality == CARD_1N:
            share = p / len(m.new_ids)
            for nw in m.new_ids:
                if nw in new_index:
                    out[:, new_index[nw]] += share
        else:
            nw = m.new_ids[0]
            if nw in new_index:
                out[:, new_index[nw]] += p
    # 未覆盖旧类的概率质量被丢弃, 重新归一化
    row_sum = out.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return out / row_sum
