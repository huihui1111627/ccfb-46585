"""模型训练编排。

训练五组模型, 全部使用同一个 SoftmaxClassifier:

  old          旧类目模型, 在训练集历史旧标注上训练 (评测时投影到新类目)
  new_auto     全量自动转换标注训练 (人工队列用最高置信猜测兜底, 即含自动转换噪声)
  new_human    仅用人工重标子集训练 (样本少但标签接近金标准)
  new_mix      自动转换标注 + 人工重标 (人工标签覆盖同图的自动标签)
  new_oracle   训练集金标准新标签 (理论上限对照, 实际业务拿不到)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .classifier import SoftmaxClassifier


@dataclass
class TrainConfig:
    epochs: int = 12
    batch_size: int = 512
    lr: float = 0.2
    l2: float = 1e-4
    seed: int = 11


def train_old_model(features: np.ndarray, old_record: np.ndarray,
                    train_mask: np.ndarray, n_old: int,
                    cfg: TrainConfig) -> SoftmaxClassifier:
    clf = SoftmaxClassifier(classes=[f"OLD_{i:03d}" for i in range(n_old)],
                            n_features=features.shape[1], l2=cfg.l2, seed=cfg.seed)
    clf.fit(features[train_mask], old_record[train_mask],
            epochs=cfg.epochs, batch_size=cfg.batch_size, lr=cfg.lr)
    return clf


def _train_new(features: np.ndarray, labels: np.ndarray,
               sample_mask: np.ndarray, n_new: int,
               cfg: TrainConfig, seed_off: int = 0) -> SoftmaxClassifier:
    clf = SoftmaxClassifier(classes=[f"NEW_{i:03d}" for i in range(n_new)],
                            n_features=features.shape[1], l2=cfg.l2,
                            seed=cfg.seed + seed_off)
    clf.fit(features[sample_mask], labels[sample_mask],
            epochs=cfg.epochs, batch_size=cfg.batch_size, lr=cfg.lr)
    return clf


def train_new_models(features: np.ndarray, new_true: np.ndarray,
                     human_new: np.ndarray, train_mask: np.ndarray,
                     auto_label: np.ndarray, confidence: np.ndarray,
                     need_review: np.ndarray, n_new: int,
                     cfg: TrainConfig) -> Dict[str, SoftmaxClassifier]:
    """训练四组新类目模型。"""
    models: Dict[str, SoftmaxClassifier] = {}

    # 1) 仅人工重标
    human_mask = train_mask & (human_new >= 0)
    models["new_human"] = _train_new(
        features, human_new, human_mask, n_new, cfg, seed_off=1)
    models["new_human"].n_train = int(human_mask.sum())  # type: ignore[attr-defined]

    # 2) 全量自动转换: 人工队列图片没有自动标签, 用置信度最高的猜测兜底
    #    (实际策略是先猜后审, 这里把猜测带进训练以暴露自动转换噪声的影响)
    # auto_label 中 -1 的位置需要兜底标签 —— 由调用方在 confidence 基础上补齐,
    # 此函数假定传入的 auto_label 已无 -1 (见 pipeline 的兜底处理)。
    auto_mask = train_mask & (auto_label >= 0)
    models["new_auto"] = _train_new(
        features, auto_label, auto_mask, n_new, cfg, seed_off=2)
    models["new_auto"].n_train = int(auto_mask.sum())  # type: ignore[attr-defined]

    # 3) 混合: 自动转换打底, 人工重标覆盖同图标签
    mix_labels = auto_label.copy()
    h_idx = np.where(human_mask)[0]
    mix_labels[h_idx] = human_new[h_idx]
    mix_mask = train_mask & (mix_labels >= 0)
    models["new_mix"] = _train_new(
        features, mix_labels, mix_mask, n_new, cfg, seed_off=3)
    models["new_mix"].n_train = int(mix_mask.sum())  # type: ignore[attr-defined]

    # 4) 金标准上限
    models["new_oracle"] = _train_new(
        features, new_true, train_mask, n_new, cfg, seed_off=4)
    models["new_oracle"].n_train = int(train_mask.sum())  # type: ignore[attr-defined]
    return models
