"""仿真数据生成: 新旧类目树、改版规则、图片特征、属性、历史标注、人工重标。

仿真设定 (全部随机过程用固定种子, 可复现):
  - 旧体系约 300 个叶子类, 14 个大类; 新体系规则驱动生成, 覆盖
    一对一/改名/挪位置/多合一/一拆多全部五种关系;
  - 每个旧叶子有特征原型 (大类偏移 + 类偏移), 图片特征 = 原型 + 高斯噪声;
  - 一拆多的子类在特征空间里有独立子原型, 且在指定属性上分布明显不同,
    这样半自动归类器才有信号可用 (也才有失败案例可看);
  - 历史旧标注含 3% 噪声; 6% 左右图片带按新类目的人工重标 (含 0.5% 噪声);
  - 15% 图片作为固定测试集, 带新类目金标准, 供所有模型同口径评测。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

GROUP_NAMES = [
    "服饰", "鞋靴", "箱包", "美妆护肤", "数码配件", "家用电器",
    "家居家纺", "厨房用品", "食品饮料", "母婴用品", "运动户外",
    "图书文娱", "汽车用品", "宠物用品",
]

# 改版规模参数
N_SPLIT = 18          # 被拆开的旧类数
N_MERGE_GROUP = 25    # 合并组数
N_RENAME = 30         # 改名类数
N_MOVE = 25           # 挪位置类数
N_GROUP = len(GROUP_NAMES)
LEAVES_PER_GROUP = 22          # 14 * 22 = 308 个旧叶子
FEATURE_DIM = 48
N_ATTR = 8
ATTR_ARITY = 4
OLD_LABEL_NOISE = 0.03
HUMAN_LABEL_NOISE = 0.005
HUMAN_RATIO_SPLIT = 0.14       # 拆分类家族里更密地抽人工重标
HUMAN_RATIO_OTHER = 0.05       # 其余类别的人工重标比例
TEST_RATIO = 0.15
FEATURE_NOISE = 0.95


@dataclass
class Dataset:
    data_dir: str
    features: np.ndarray          # (N, D) float32
    attrs: np.ndarray             # (N, N_ATTR) uint8
    old_record: np.ndarray        # (N,) 历史旧标注 (含噪), 旧类下标
    new_true: np.ndarray          # (N,) 新类目金标准, 新类下标
    human_new: np.ndarray         # (N,) 人工重标, -1 表示未重标
    is_test: np.ndarray           # (N,) bool
    is_split_img: np.ndarray      # (N,) 是否属于一拆多家族
    old_ids: List[str]
    new_ids: List[str]
    attr_names: List[str]
    attr_values: List[List[str]]
    meta: dict

    @property
    def n_images(self) -> int:
        return self.features.shape[0]

    @property
    def train_mask(self) -> np.ndarray:
        return ~self.is_test


def _softmax_np(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def generate(out_dir: str, n_images: int = 240_000, seed: int = 20261202) -> Dataset:
    os.makedirs(out_dir, exist_ok=True)
    rng_tax = np.random.default_rng(seed)
    rng_feat = np.random.default_rng(seed + 1)
    rng_lab = np.random.default_rng(seed + 2)

    # ------------------------------------------------------------------ 1. 旧类目树
    old_nodes = [{"id": "L0", "name": "商品根节点", "parent": None}]
    old_ids: List[str] = []
    old_node_name: Dict[str, str] = {}
    leaf_group: Dict[str, int] = {}
    for g in range(N_GROUP):
        gid = f"OG_{g:02d}"
        old_nodes.append({"id": gid, "name": GROUP_NAMES[g], "parent": "L0"})
        for k in range(LEAVES_PER_GROUP):
            oid = f"OLD_{g * LEAVES_PER_GROUP + k:03d}"
            lname = f"{GROUP_NAMES[g]}{k + 1:02d}号"
            old_nodes.append({"id": oid, "name": lname, "parent": gid})
            old_ids.append(oid)
            old_node_name[oid] = lname
            leaf_group[oid] = g
    n_old = len(old_ids)

    # ------------------------------------------------------------------ 2. 分配改版关系
    perm = rng_tax.permutation(n_old)
    split_old = perm[:N_SPLIT]
    cursor = N_SPLIT
    merge_leaf_count = 2 * N_MERGE_GROUP + 5          # 20 个二合一 + 5 个三合一
    merge_pool = perm[cursor:cursor + merge_leaf_count]
    cursor += merge_leaf_count
    merge_groups: List[np.ndarray] = []
    p = 0
    for gi in range(N_MERGE_GROUP):
        size = 3 if gi < 5 else 2
        merge_groups.append(merge_pool[p:p + size])
        p += size
    rename_old = perm[cursor:cursor + N_RENAME]
    cursor += N_RENAME
    move_old = perm[cursor:cursor + N_MOVE]
    cursor += N_MOVE
    one2one_old = perm[cursor:]
    merge_of: Dict[int, int] = {}
    for gi, grp in enumerate(merge_groups):
        for oi in grp:
            merge_of[int(oi)] = gi

    # ------------------------------------------------------------------ 3. 生成新类目树与规则
    new_nodes = [{"id": "L0", "name": "商品根节点", "parent": None}]
    new_group_id: Dict[int, str] = {}
    for g in range(N_GROUP):
        gid = f"NG_{g:02d}"
        new_group_id[g] = gid
        new_nodes.append({"id": gid, "name": GROUP_NAMES[g], "parent": "L0"})

    new_ids: List[str] = []
    rules: List[dict] = []
    # 新叶子 -> (所属新大类)
    new_leaf_group: List[int] = []
    # 新叶子 -> 来源旧叶子下标列表
    new_sources: List[List[int]] = []
    # 拆分家族: 旧类下标 -> 新叶子下标列表
    split_families: Dict[int, List[int]] = {}

    def add_new_leaf(name: str, group_idx: int, sources: List[int]) -> int:
        nidx = len(new_ids)
        nid = f"NEW_{nidx:03d}"
        new_nodes.append({"id": nid, "name": name,
                          "parent": new_group_id[group_idx]})
        new_ids.append(nid)
        new_leaf_group.append(group_idx)
        new_sources.append(sources)
        return nidx

    # 3a. 一对一 (含改名/挪位置)
    for oi in one2one_old:
        oid = old_ids[oi]
        g = leaf_group[oid]
        nidx = add_new_leaf(old_node_name[oid], g, [int(oi)])
        rules.append({"type": "one_to_one", "old": oid, "new": new_ids[nidx]})
    for oi in rename_old:
        oid = old_ids[oi]
        g = leaf_group[oid]
        nidx = add_new_leaf(f"{old_node_name[oid]}·改版新标", g, [int(oi)])
        rules.append({"type": "rename", "old": oid, "new": new_ids[nidx]})
    for oi in move_old:
        oid = old_ids[oi]
        src_g = leaf_group[oid]
        tgt_g = (src_g + 1 + int(rng_tax.integers(N_GROUP - 1))) % N_GROUP
        nidx = add_new_leaf(old_node_name[oid], tgt_g, [int(oi)])
        rules.append({"type": "move", "old": oid, "new": new_ids[nidx]})
    # 3b. 多合一
    for gi, grp in enumerate(merge_groups):
        g = leaf_group[old_ids[int(grp[0])]]
        nidx = add_new_leaf(f"{GROUP_NAMES[g]}合并类{gi + 1:02d}", g,
                            [int(x) for x in grp])
        rules.append({"type": "merge",
                      "olds": [old_ids[int(x)] for x in grp],
                      "new": new_ids[nidx]})
    # 3c. 一拆多
    for oi in split_old:
        oid = old_ids[oi]
        g = leaf_group[oid]
        old_name = old_node_name[oid]
        k_parts = 2 + int(rng_tax.integers(2))      # 拆成 2 或 3 个
        children = []
        family = []
        for k in range(k_parts):
            nidx = add_new_leaf(f"{old_name}·细分{k + 1}", g, [int(oi)])
            children.append(new_ids[nidx])
            family.append(nidx)
        split_families[int(oi)] = family
        rules.append({"type": "split", "old": oid, "news": children})

    n_new = len(new_ids)

    # ------------------------------------------------------------------ 4. 特征原型
    group_shift = rng_feat.normal(0, 0.9, size=(N_GROUP, FEATURE_DIM))
    old_proto = rng_feat.normal(0, 1.5, size=(n_old, FEATURE_DIM))
    for oi in range(n_old):
        old_proto[oi] += group_shift[leaf_group[old_ids[oi]]]
    # 拆分子类的独立子原型 (与父原型靠近, 保留部分可分性同时制造边界样本)
    sub_proto: Dict[int, np.ndarray] = {}
    for oi, family in split_families.items():
        for nidx in family:
            sub_proto[nidx] = old_proto[oi] + rng_feat.normal(
                0, 0.55, size=FEATURE_DIM)

    # ------------------------------------------------------------------ 5. 属性生成模型
    attr_names = [f"属性{c + 1}" for c in range(N_ATTR)]
    attr_values = [[f"{attr_names[c]}-值{v}" for v in range(ATTR_ARITY)]
                   for c in range(N_ATTR)]
    # attr_logits[nw, attr, value]
    attr_logits = np.zeros((n_new, N_ATTR, ATTR_ARITY))
    # 每个新叶子一份温和的属性偏好 (大类基线 + 叶子偏移)
    for nidx in range(n_new):
        attr_logits[nidx] = (
            rng_feat.normal(0, 0.6, size=(N_ATTR, ATTR_ARITY))
            + 0.5 * group_shift[new_leaf_group[nidx], :N_ATTR, None][..., :1]
        )
    # 拆分家族: 每个家族指定 2 个弱信号属性, 各子类偏好不同取值
    # (刻意做成弱信号: 归类器能显著优于瞎猜, 但边界图片会落到置信阈值以下)
    family_signal_attr: Dict[int, List[int]] = {}
    for oi, family in split_families.items():
        sig = list(rng_feat.choice(N_ATTR, size=2, replace=False))
        family_signal_attr[oi] = [int(a) for a in sig]
        for k, nidx in enumerate(family):
            for a in sig:
                attr_logits[nidx, a] = -0.9
                attr_logits[nidx, a, k % ATTR_ARITY] = 1.1
    attr_probs = _softmax_np(attr_logits)

    # ------------------------------------------------------------------ 6. 生成图片
    # 每个新叶子的图片量: 均匀 + 抖动, 保证小类也有样本
    weights = rng_feat.dirichlet(np.ones(n_new) * 1.5) * n_images
    counts = np.maximum(weights.astype(int), 30)
    counts[: n_images - counts.sum()] += 1 if counts.sum() < n_images else 0
    # 修正可能的超发
    if counts.sum() > n_images:
        diff = counts.sum() - n_images
        big = np.argsort(-counts)
        for bi in big:
            take = min(int(diff), int(counts[bi]) - 30)
            counts[bi] -= take
            diff -= take
            if diff <= 0:
                break

    features = np.zeros((n_images, FEATURE_DIM), dtype=np.float32)
    attrs = np.zeros((n_images, N_ATTR), dtype=np.uint8)
    new_true = np.zeros(n_images, dtype=np.int32)
    old_true = np.zeros(n_images, dtype=np.int32)
    is_split_img = np.zeros(n_images, dtype=bool)

    slot = 0
    for nidx in range(n_new):
        m = int(counts[nidx])
        sources = new_sources[nidx]
        # 该新类图片来自哪个旧类 (合并类在多个旧原型间均匀取)
        src = rng_lab.choice(sources, size=m)
        old_true[slot:slot + m] = src
        new_true[slot:slot + m] = nidx
        if nidx in sub_proto:
            proto = sub_proto[nidx]
            is_split_img[slot:slot + m] = True
        else:
            proto = old_proto[src]            # (m, D)
        features[slot:slot + m] = proto + rng_lab.normal(
            0, FEATURE_NOISE, size=(m, FEATURE_DIM))
        probs = attr_probs[nidx]              # (N_ATTR, ARITY)
        for a in range(N_ATTR):
            attrs[slot:slot + m, a] = rng_lab.choice(
                ATTR_ARITY, size=m, p=probs[a])
        slot += m

    # 历史旧标注 = 真实旧来源 + 3% 噪声翻转
    old_record = old_true.copy()
    flip = rng_lab.random(n_images) < OLD_LABEL_NOISE
    old_record[flip] = rng_lab.integers(0, n_old, size=int(flip.sum()))

    # ------------------------------------------------------------------ 7. 测试集 & 人工重标
    is_test = np.zeros(n_images, dtype=bool)
    rng_split = np.random.default_rng(seed + 3)
    for nidx in range(n_new):
        idx = np.where(new_true == nidx)[0]
        n_test = max(1, int(round(len(idx) * TEST_RATIO)))
        chosen = rng_split.choice(idx, size=n_test, replace=False)
        is_test[chosen] = True

    human_new = np.full(n_images, -1, dtype=np.int32)
    rng_h = np.random.default_rng(seed + 4)
    train_idx = np.where(~is_test)[0]
    # 拆分家族提高抽样比例, 保证归类器有训练样本
    p_vec = np.where(is_split_img[train_idx], HUMAN_RATIO_SPLIT, HUMAN_RATIO_OTHER)
    picked = train_idx[rng_h.random(len(train_idx)) < p_vec]
    human_new[picked] = new_true[picked]
    h_noise = rng_h.random(len(picked)) < HUMAN_LABEL_NOISE
    human_new[picked[h_noise]] = rng_h.integers(0, n_new, size=int(h_noise.sum()))
    # 人工重标会回看原图核对, 这些图片的旧记录恢复为真实旧来源
    # (否则 3% 旧标注噪声会把拆分家族的训练样本打散到别的旧类)
    old_record[picked] = old_true[picked]

    # ------------------------------------------------------------------ 8. 落盘
    # float32 存储: float16 的下溢次正规数转回 float32 后会让 BLAS matmul 报警
    np.save(os.path.join(out_dir, "features.npy"), features)
    np.save(os.path.join(out_dir, "attrs.npy"), attrs)
    np.savez_compressed(
        os.path.join(out_dir, "labels.npz"),
        old_record=old_record, old_true=old_true, new_true=new_true,
        human_new=human_new, is_test=is_test, is_split_img=is_split_img)
    with open(os.path.join(out_dir, "old_taxonomy.json"), "w",
              encoding="utf-8") as f:
        json.dump({"version": "v1", "nodes": old_nodes}, f,
                  ensure_ascii=False, indent=1)
    with open(os.path.join(out_dir, "new_taxonomy.json"), "w",
              encoding="utf-8") as f:
        json.dump({"version": "v2", "nodes": new_nodes}, f,
                  ensure_ascii=False, indent=1)
    with open(os.path.join(out_dir, "rules.json"), "w",
              encoding="utf-8") as f:
        json.dump(rules, f, ensure_ascii=False, indent=1)

    meta = {
        "seed": seed, "n_images": n_images, "n_old": n_old, "n_new": n_new,
        "feature_dim": FEATURE_DIM, "n_attr": N_ATTR, "attr_arity": ATTR_ARITY,
        "counts_per_new_class": counts.tolist(),
        "split_families": {old_ids[oi]: [new_ids[x] for x in fam]
                           for oi, fam in split_families.items()},
        "family_signal_attr": {old_ids[oi]: [attr_names[a] for a in attrs_]
                               for oi, attrs_ in family_signal_attr.items()},
        "old_label_noise": OLD_LABEL_NOISE,
        "human_label_noise": HUMAN_LABEL_NOISE,
        "n_human_relabeled": int((human_new >= 0).sum()),
        "n_test": int(is_test.sum()),
    }
    with open(os.path.join(out_dir, "meta.json"), "w",
              encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)

    return Dataset(
        data_dir=out_dir, features=features, attrs=attrs,
        old_record=old_record, new_true=new_true, human_new=human_new,
        is_test=is_test, is_split_img=is_split_img,
        old_ids=old_ids, new_ids=new_ids,
        attr_names=attr_names, attr_values=attr_values, meta=meta)


def load_dataset(data_dir: str) -> Dataset:
    """从磁盘读回数据集 (特征转 float32 供训练使用)。"""
    features = np.load(os.path.join(data_dir, "features.npy")).astype(np.float32)
    attrs = np.load(os.path.join(data_dir, "attrs.npy"))
    lab = np.load(os.path.join(data_dir, "labels.npz"))
    with open(os.path.join(data_dir, "old_taxonomy.json"), encoding="utf-8") as f:
        old_tax = json.load(f)
    with open(os.path.join(data_dir, "new_taxonomy.json"), encoding="utf-8") as f:
        new_tax = json.load(f)
    with open(os.path.join(data_dir, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    # 叶子规则: 没有任何节点以它为 parent
    parent_set = {n.get("parent") for n in old_tax["nodes"]}
    old_ids = [n["id"] for n in old_tax["nodes"] if n["id"] not in parent_set]
    new_ids = [n["id"] for n in new_tax["nodes"] if n["id"] not in parent_set]
    attr_names = [f"属性{c + 1}" for c in range(meta["n_attr"])]
    attr_values = [[f"{attr_names[c]}-值{v}" for v in range(meta["attr_arity"])]
                   for c in range(meta["n_attr"])]
    return Dataset(
        data_dir=data_dir, features=features, attrs=attrs,
        old_record=lab["old_record"], new_true=lab["new_true"],
        human_new=lab["human_new"], is_test=lab["is_test"],
        is_split_img=lab["is_split_img"], old_ids=old_ids, new_ids=new_ids,
        attr_names=attr_names, attr_values=attr_values, meta=meta)
