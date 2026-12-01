"""单元测试: 规则矛盾检测、关系解析、标注转换、旧模型投影、评测口径。"""
import numpy as np
import pytest

from taxonomy.classifier import SoftmaxClassifier
from taxonomy.convert import (SplitResolver, convert_labels, one_hot_attrs,
                              project_old_proba)
from taxonomy.evaluate import (accuracy_with_coverage, aggregate,
                               class_groups, evaluate)
from taxonomy.taxonomy import (CARD_11, CARD_1N, CARD_N1, Taxonomy,
                               resolve_mappings)


# --------------------------------------------------------------------------- 测试夹具
def _tax(version, spec):
    """spec: [(id, name, parent)]; 自动补根节点。"""
    nodes = [{"id": "R", "name": "根", "parent": None}]
    for nid, name, parent in spec:
        nodes.append({"id": nid, "name": name,
                      "parent": parent if parent else "R"})
    return Taxonomy.from_dict({"version": version, "nodes": nodes})


def _taxonomies():
    old = _tax("v1", [
        ("G1", "大类一", "R"), ("G2", "大类二", "R"),
        ("O1", "类一", "G1"), ("O2", "类二", "G1"),
        ("O3", "类三", "G2"), ("O4", "类四", "G2"),
        ("O5", "类五", "G1"),
    ])
    new = _tax("v2", [
        ("H1", "大类一", "R"), ("H2", "大类二", "R"),
        ("N1", "类一", "H1"), ("N2", "类二改名", "H1"),
        ("N3", "类三挪来", "H1"),
        ("N4", "三四合并", "H2"),
        ("N5", "类五甲", "H1"), ("N6", "类五乙", "H1"),
    ])
    return old, new


@pytest.fixture
def taxonomies():
    return _taxonomies()


@pytest.fixture
def good_rules():
    return [
        {"type": "one_to_one", "old": "O1", "new": "N1"},
        {"type": "rename", "old": "O2", "new": "N2"},
        {"type": "move", "old": "O3", "new": "N3"},
        {"type": "merge", "olds": ["O3", "O4"], "new": "N4"},  # 故意矛盾, 用例里替换
        {"type": "split", "old": "O5", "news": ["N5", "N6"]},
    ]


# --------------------------------------------------------------------------- 1. 关系解析
def test_clean_rules_resolve_all_cardinalities(taxonomies):
    old, new = taxonomies
    rules = [
        {"type": "one_to_one", "old": "O1", "new": "N1"},
        {"type": "move", "old": "O3", "new": "N3"},
        {"type": "merge", "olds": ["O2", "O4"], "new": "N4"},
        {"type": "split", "old": "O5", "news": ["N5", "N6"]},
    ]
    res = resolve_mappings(old, new, rules)
    assert not [i for i in res.issues if i["level"] == "error"]
    assert res.mappings["O1"].cardinality == CARD_11
    assert res.mappings["O1"].relation == "one_to_one"
    assert res.mappings["O3"].relation == "move"
    assert res.mappings["O2"].cardinality == CARD_N1
    assert res.mappings["O4"].merge_partners == ["O2"]
    assert res.mappings["O5"].cardinality == CARD_1N
    assert res.mappings["O5"].new_ids == ["N5", "N6"]
    # 新类来源
    assert set(res.new_sources["N4"]) == {"O2", "O4"}
    # 边去重
    assert len({(e["old"], e["new"]) for e in res.edges}) == len(res.edges)


def test_rename_vs_move_classification(taxonomies):
    old, new = taxonomies
    # O2 同名? 这里改名: 旧"类二" -> 新"类二改名", 父类同名 => rename
    res = resolve_mappings(old, new, [
        {"type": "rename", "old": "O2", "new": "N2"}])
    assert res.mappings["O2"].relation == "rename"
    # O3 旧父 G2(大类二) -> 新父 H1(大类一), 名字也变 => move 优先
    res2 = resolve_mappings(old, new, [
        {"type": "move", "old": "O3", "new": "N3"}])
    assert res2.mappings["O3"].relation == "move"


# --------------------------------------------------------------------------- 2. 矛盾检测
def test_duplicate_old_rule_is_error(taxonomies, good_rules):
    old, new = taxonomies
    rules = [r for r in good_rules if r["type"] != "merge"]
    rules.append({"type": "rename", "old": "O1", "new": "N2"})  # O1 重复
    res = resolve_mappings(old, new, rules)
    codes = {i["code"] for i in res.issues if i["level"] == "error"}
    assert "duplicate_old" in codes


def test_conflicting_new_is_error(taxonomies):
    old, new = taxonomies
    rules = [
        {"type": "one_to_one", "old": "O1", "new": "N1"},
        {"type": "one_to_one", "old": "O2", "new": "N1"},  # 争抢 N1
    ]
    res = resolve_mappings(old, new, rules)
    assert any(i["code"] == "conflicting_new" and i["level"] == "error"
               for i in res.issues)


def test_merge_member_declared_elsewhere_is_error(taxonomies, good_rules):
    old, new = taxonomies
    rules = list(good_rules)  # O3 既 move 又在 merge 里
    res = resolve_mappings(old, new, rules)
    assert any(i["code"] == "duplicate_old" for i in res.issues)
    # 矛盾时不产生半截合并映射
    assert "O4" not in res.mappings or res.mappings["O4"].rule_index != 3


def test_unknown_and_non_leaf_refs(taxonomies):
    old, new = taxonomies
    rules = [
        {"type": "one_to_one", "old": "G1", "new": "N1"},   # 非叶子
        {"type": "one_to_one", "old": "O1", "new": "XXX"},  # 不存在
    ]
    res = resolve_mappings(old, new, rules)
    codes = {i["code"] for i in res.issues}
    assert "not_leaf" in codes and "unknown_id" in codes


def test_coverage_warnings(taxonomies):
    old, new = taxonomies
    rules = [{"type": "one_to_one", "old": "O1", "new": "N1"}]
    res = resolve_mappings(old, new, rules)
    warnings = [i for i in res.issues if i["level"] == "warning"]
    codes = {i["code"] for i in warnings}
    assert "old_unmapped" in codes and "new_uncovered" in codes


def test_bad_rule_type_and_missing_fields(taxonomies):
    old, new = taxonomies
    res = resolve_mappings(old, new, [
        {"type": "weird", "old": "O1"},
        {"type": "merge", "olds": ["O1"]},
    ])
    codes = {i["code"] for i in res.issues}
    assert "bad_rule_type" in codes and "missing_field" in codes


# --------------------------------------------------------------------------- 3. 分类器
def test_softmax_classifier_learns_linearly_separable():
    rng = np.random.default_rng(0)
    centers = rng.normal(0, 1, size=(4, 10))
    y = rng.integers(0, 4, size=2000)
    x = centers[y] + rng.normal(0, 0.3, size=(2000, 10))
    clf = SoftmaxClassifier(classes=[f"c{i}" for i in range(4)],
                            n_features=10, l2=1e-3, seed=3)
    losses = clf.fit(x, y, epochs=40, batch_size=128, lr=0.15)
    assert losses[-1] < losses[0]
    assert (clf.predict(x) == y).mean() > 0.9
    p = clf.predict_proba(x)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-6)


# --------------------------------------------------------------------------- 4. 转换与投影
class _FakeDataset:
    def __init__(self, features, attrs, old_record, human_new, is_split, meta):
        self.features = features
        self.attrs = attrs
        self.old_record = old_record
        self.human_new = human_new
        self.is_split_img = is_split
        self.meta = meta
        self.n_images = features.shape[0]


def test_conversion_and_projection():
    rng = np.random.default_rng(5)
    old, new = _taxonomies()
    old_ids = ["O1", "O2", "O3", "O4", "O5"]
    new_ids = ["N1", "N2", "N3", "N4", "N5", "N6"]
    rules = [
        {"type": "one_to_one", "old": "O1", "new": "N1"},
        {"type": "move", "old": "O3", "new": "N3"},
        {"type": "merge", "olds": ["O2", "O4"], "new": "N4"},
        {"type": "split", "old": "O5", "news": ["N5", "N6"]},
    ]
    mapping = resolve_mappings(old, new, rules)
    n, d, arity, n_attr = 400, 8, 3, 2

    # 构造数据: O5 拆分家族, 子类 N5/N6 在属性0上强可分
    old_record = rng.integers(0, 5, size=n)
    attrs = rng.integers(0, arity, size=(n, n_attr)).astype(np.uint8)
    new_true = np.zeros(n, dtype=np.int32)
    is_split = old_record == 4
    sub = rng.integers(0, 2, size=n)  # 0->N5(idx4), 1->N6(idx5)
    attrs[is_split, 0] = sub[is_split]
    features = rng.normal(0, 1, size=(n, d)).astype(np.float32)
    for i in np.where(is_split)[0]:
        features[i] += np.where(np.arange(d) < 4, sub[i] * 2.0 - 1, 0)
    # 其它类的金标准新标签按规则推
    det_map = {0: 0, 2: 2}  # O1->N1, O3->N3
    for i in range(n):
        oi = old_record[i]
        if oi in det_map:
            new_true[i] = det_map[oi]
        elif oi in (1, 3):
            new_true[i] = 3   # N4
        else:
            new_true[i] = 4 + sub[i]

    human_new = np.full(n, -1, dtype=np.int32)
    split_rows = np.where(is_split)[0]
    h_idx = rng.choice(split_rows, size=min(80, len(split_rows)), replace=False)
    human_new[h_idx] = new_true[h_idx]
    old_proba = np.full((n, 5), 0.2)
    old_proba[np.arange(n), old_record] = 0.8
    old_proba = old_proba / old_proba.sum(axis=1, keepdims=True)

    ds = _FakeDataset(features, attrs, old_record, human_new, is_split,
                      {"attr_arity": arity})
    resolver = SplitResolver(mapping, old_ids, new_ids,
                             attr_arity=arity, feature_dim=d, threshold=0.55)
    resolver.fit(features, one_hot_attrs(attrs, arity), old_proba,
                 human_new, old_record)
    assert "O5" in resolver.trained_families

    conv = convert_labels(mapping, old_ids, new_ids, ds, old_proba, resolver)
    # 确定型关系全部自动转换、置信度 1、不复核
    det_rows = ~is_split
    assert np.all(conv.auto_label[det_rows] >= 0)
    assert np.allclose(conv.confidence[det_rows], 1.0)
    assert not conv.need_review[det_rows].any()
    # 多合一: O2/O4 都落到 N4(idx=3)
    assert np.all(conv.auto_label[np.isin(old_record, [1, 3])] == 3)
    # 拆分家族: 自动部分预测正确 (信号足够强), 复核率在 [0,1)
    sp_auto = is_split & ~conv.need_review
    assert (conv.auto_label[sp_auto] == new_true[sp_auto]).mean() > 0.85
    assert 0.0 <= conv.review_rate < 0.5

    # 投影: 概率归一; 拆分家族 O5 的概率均分给 N5/N6
    proj = project_old_proba(old_proba[:3], mapping, old_ids, new_ids)
    assert np.allclose(proj.sum(axis=1), 1.0)
    assert np.allclose(proj[:, 4], proj[:, 5])          # 均分
    assert proj[0, old_record[0] if old_record[0] < 4 else 0] >= 0


def test_resolver_tolerates_out_of_family_human_noise():
    """人工重标带少量噪声时, 家族外的噪声标签不应导致训练崩溃。"""
    rng = np.random.default_rng(7)
    old = _tax("v1", [("G1", "大类一", "R"), ("O5", "类五", "G1")])
    new = _tax("v2", [("H1", "大类一", "R"),
                      ("N5", "类五甲", "H1"), ("N6", "类五乙", "H1")])
    mapping = resolve_mappings(
        old, new, [{"type": "split", "old": "O5", "news": ["N5", "N6"]}])
    n, d, arity = 300, 6, 3
    attrs = rng.integers(0, arity, size=(n, 2)).astype(np.uint8)
    sub = rng.integers(0, 2, size=n)
    attrs[:, 0] = sub
    features = (rng.normal(size=(n, d)) + sub[:, None] * 1.5).astype(np.float32)
    old_record = np.zeros(n, dtype=np.int32)
    human_new = np.full(n, -1, dtype=np.int32)
    truth = sub.copy()          # N5->0, N6->1
    idx = rng.choice(n, size=200, replace=False)
    human_new[idx] = truth[idx]
    # 注入约 10% 家族外噪声标签 (合法下标但不属于该家族, 拟合时应被剔除)
    noisy = idx[:20]
    human_new[noisy] = 2        # 家族外下标
    old_proba = np.ones((n, 1))
    resolver = SplitResolver(mapping, ["O5"], ["N5", "N6"], arity, d,
                             threshold=0.5)
    resolver.fit(features, one_hot_attrs(attrs, arity), old_proba,
                 human_new, old_record)
    assert resolver.trained_families == ["O5"]
    conv = convert_labels(mapping, ["O5"], ["N5", "N6"],
                          _FakeDataset(features, attrs, old_record, human_new,
                                       np.ones(n, bool), {"attr_arity": arity}),
                          old_proba, resolver)
    auto = ~conv.need_review
    assert (conv.auto_label[auto] == truth[auto]).mean() > 0.9
    # 每新类都有复核候选统计且非负
    assert all(r["n_review_candidate"] >= 0 for r in conv.per_class)


def test_untrained_family_goes_full_review():
    """人工重标覆盖不到的拆分家族: 整族进人工队列, 不硬猜。"""
    rng = np.random.default_rng(6)
    old = _tax("v1", [("G1", "大类一", "R"), ("O5", "类五", "G1")])
    new = _tax("v2", [("H1", "大类一", "R"),
                      ("N5", "类五甲", "H1"), ("N6", "类五乙", "H1")])
    mapping = resolve_mappings(
        old, new, [{"type": "split", "old": "O5", "news": ["N5", "N6"]}])
    n = 50
    ds = _FakeDataset(
        rng.normal(size=(n, 6)).astype(np.float32),
        rng.integers(0, 3, size=(n, 2)).astype(np.uint8),
        np.zeros(n, dtype=np.int32), np.full(n, -1, dtype=np.int32),
        np.ones(n, dtype=bool), {"attr_arity": 3})
    old_proba = np.full((n, 1), 1.0)
    resolver = SplitResolver(mapping, ["O5"], ["N5", "N6"], 3, 6)
    resolver.fit(ds.features, one_hot_attrs(ds.attrs, 3), old_proba,
                 ds.human_new, ds.old_record)
    assert resolver.fallback_families == ["O5"]
    conv = convert_labels(mapping, ["O5"], ["N5", "N6"], ds, old_proba, resolver)
    assert conv.need_review.all()
    assert np.all(conv.auto_label == -1)


# --------------------------------------------------------------------------- 5. 评测口径
def test_evaluate_metrics_and_groups():
    old, new = _taxonomies()
    rules = [
        {"type": "one_to_one", "old": "O1", "new": "N1"},
        {"type": "merge", "olds": ["O2", "O4"], "new": "N4"},
        {"type": "split", "old": "O5", "news": ["N5", "N6"]},
        {"type": "move", "old": "O3", "new": "N3"},
    ]
    mapping = resolve_mappings(old, new, rules)
    new_ids = ["N1", "N2", "N3", "N4", "N5", "N6"]
    y_true = np.array([0, 0, 1, 2, 3, 3, 4, 5, 4, 5])
    proba = np.full((10, 6), 0.01)
    proba[np.arange(10), y_true] = 0.9          # 完美分类器
    res = evaluate(proba, y_true, mapping, new_ids)
    assert res["overall"]["accuracy"] == 1.0
    assert res["overall"]["macro_f1"] == 1.0
    groups = class_groups(mapping, new_ids)
    assert set(groups["split"]) == {4, 5}
    assert groups["merge"] == [3]
    assert set(groups["other"]) == {0, 2}
    # 丢弃拆分: 覆盖 6/10, 子集准确率 1 => 有效准确率 0.6
    assert res["drop_splits"]["coverage"] == pytest.approx(0.6)
    assert res["drop_splits"]["effective_accuracy"] == pytest.approx(0.6)
    assert accuracy_with_coverage(1.0, 0.6) == 0.6


def test_aggregate_handles_unsupported_classes():
    # 只有 3 个类出现, 其余类零支持, 宏 F1 不应产生 nan
    y = np.array([0, 1, 2, 0])
    out = aggregate(y, y, n_classes=6)
    assert not np.isnan(out["macro_f1"])
    assert out["accuracy"] == 1.0
