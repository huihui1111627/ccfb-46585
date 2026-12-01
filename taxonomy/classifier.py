"""一个纯 numpy 实现的可训练多分类器 (softmax 回归 + 小批量 SGD)。

刻意不依赖 sklearn/torch: 仿真场景下线性可分的数据用 softmax 回归足够,
同时训练/预测/存取全部透明, 方便在报告里逐类拆解指标。
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

# numpy 2.0.x + macOS Accelerate 后端会对结果完全有限的 matmul 误报
# divide-by-zero/overflow/invalid 浮点告警 (上游已知问题), 训练热路径上屏蔽之
_BLAS_WARNING = (RuntimeWarning, )


def _matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*(divide by zero|overflow|invalid value).*matmul.*",
            category=RuntimeWarning)
        return a @ b


@dataclass
class SoftmaxClassifier:
    """多类 softmax 回归。

    输入 x: (n, d), 模型 logits = x @ W + b, W: (d, K), b: (K,)
    """
    classes: List[str]
    n_features: int
    l2: float = 1e-4
    seed: int = 0
    W: Optional[np.ndarray] = None
    b: Optional[np.ndarray] = None

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    def _init_params(self) -> None:
        rng = np.random.default_rng(self.seed)
        scale = 1.0 / np.sqrt(self.n_features)
        self.W = rng.normal(0, scale, size=(self.n_features, self.n_classes))
        self.b = np.zeros(self.n_classes)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        # 先截断再平移, 避免极端权重下 matmul 溢出到 inf/nan
        z = np.clip(logits, -50, 50)
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.W is None or self.b is None:
            raise RuntimeError("模型尚未训练")
        return self._softmax(_matmul(x, self.W) + self.b)

    def predict(self, x: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(x)
        return proba.argmax(axis=1)

    def fit(self, x: np.ndarray, y: np.ndarray, *, epochs: int = 12,
            batch_size: int = 256, lr: float = 0.2,
            verbose: bool = False) -> List[float]:
        """训练。y 为对 self.classes 的整数下标。返回每个 epoch 的平均损失。"""
        n = x.shape[0]
        if self.W is None:
            self._init_params()
        rng = np.random.default_rng(self.seed + 1)
        y = np.asarray(y, dtype=np.int64)
        losses = []
        for ep in range(epochs):
            perm = rng.permutation(n)
            ep_loss, nb = 0.0, 0
            for s in range(0, n, batch_size):
                idx = perm[s:s + batch_size]
                xb, yb = x[idx], y[idx]
                proba = self._softmax(_matmul(xb, self.W) + self.b)
                # 交叉熵损失 (含 L2)
                loss = -np.log(proba[np.arange(len(yb)), yb] + 1e-12).mean()
                loss += 0.5 * self.l2 * (self.W ** 2).sum()
                # 反向传播
                onehot = np.zeros_like(proba)
                onehot[np.arange(len(yb)), yb] = 1.0
                gl = (proba - onehot) / len(yb)
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message=".*(divide by zero|overflow|invalid value).*matmul.*",
                        category=RuntimeWarning)
                    grad_W = _matmul(xb.T, gl) + self.l2 * self.W
                grad_b = gl.sum(axis=0)
                # 全局梯度裁剪, 防止个别批次把参数推到溢出区
                gnorm = np.sqrt((grad_W ** 2).sum() + (grad_b ** 2).sum())
                if gnorm > 5.0:
                    scale = 5.0 / gnorm
                    grad_W *= scale
                    grad_b *= scale
                self.W -= lr * grad_W
                self.b -= lr * grad_b
                # 参数范数硬约束, 彻底避免 logits 溢出
                pnorm = np.sqrt((self.W ** 2).sum() + (self.b ** 2).sum())
                if pnorm > 20.0:
                    scale = 20.0 / pnorm
                    self.W *= scale
                    self.b *= scale
                ep_loss += loss
                nb += 1
            losses.append(float(ep_loss / nb))
            if verbose:
                print(f"  epoch {ep + 1}/{epochs}  loss={losses[-1]:.4f}")
        return losses

    def save(self, path: str) -> None:
        if self.W is None:
            raise RuntimeError("模型尚未训练, 无法保存")
        np.savez_compressed(
            path, W=self.W, b=self.b,
            classes=np.array(self.classes, dtype=object),
            n_features=np.array(self.n_features))

    @classmethod
    def load(cls, path: str) -> "SoftmaxClassifier":
        data = np.load(path, allow_pickle=True)
        clf = cls(classes=list(data["classes"]),
                  n_features=int(data["n_features"]))
        clf.W = data["W"]
        clf.b = data["b"]
        return clf
