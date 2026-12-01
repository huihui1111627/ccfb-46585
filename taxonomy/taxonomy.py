"""新旧类目与改版规则的解析、关系梳理与矛盾检测。

数据文件约定 (JSON):

taxonomy 文件 (新旧同构):
  {"version": "v1", "nodes": [
      {"id": "L0", "name": "根", "parent": null},
      {"id": "A", "name": "服装", "parent": "L0"},
      {"id": "A1", "name": "连衣裙", "parent": "A"}, ...]}

改版说明 rules 文件, 每条规则描述一个或一组旧叶子类的去向:
  [{"type": "one_to_one"|"rename"|"move", "old": "A1", "new": "B1"},
   {"type": "merge", "olds": ["A2","A3"], "new": "B2"},
   {"type": "split", "old": "A4", "news": ["B3","B4"]}]

五类业务关系最终都会被归并为三种*叶子映射基数*:
  1:1   一对一 / 改名 / 挪位置 (区别只在父节点和名称是否变化, 标注映射完全确定)
  n:1   多合一 (merge)
  1:n   一拆多 (split) —— 旧标注无法直接确定新类, 交给 convert 模块半自动归类
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# 叶子映射基数
CARD_11 = "one_to_one"   # 一对一 (含改名/挪位置)
CARD_N1 = "many_to_one"  # 多合一
CARD_1N = "one_to_many"  # 一拆多


@dataclass
class Taxonomy:
    """一棵类目树。"""
    version: str
    nodes: List[dict]
    _parent: Dict[str, Optional[str]] = field(default_factory=dict)
    _name: Dict[str, str] = field(default_factory=dict)
    _children: Dict[str, List[str]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str) -> "Taxonomy":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict) -> "Taxonomy":
        nodes = data["nodes"]
        parent, name, children = {}, {}, {}
        for n in nodes:
            nid = n["id"]
            parent[nid] = n.get("parent")
            name[nid] = n["name"]
            children.setdefault(nid, [])
            if n.get("parent") is not None:
                children.setdefault(n["parent"], []).append(nid)
        return cls(version=data["version"], nodes=nodes,
                   _parent=parent, _name=name, _children=children)

    def to_dict(self) -> dict:
        return {"version": self.version, "nodes": self.nodes}

    @property
    def ids(self) -> List[str]:
        return [n["id"] for n in self.nodes]

    @property
    def leaves(self) -> List[str]:
        """没有子节点的节点即叶子 (类目体系里叶子才是可标注的类)。"""
        return [nid for nid in self.ids if not self._children.get(nid)]

    def parent(self, nid: str) -> Optional[str]:
        return self._parent[nid]

    def name(self, nid: str) -> str:
        return self._name[nid]

    def path(self, nid: str) -> List[str]:
        """从根到该节点的 id 路径。"""
        out = []
        cur: Optional[str] = nid
        while cur is not None:
            out.append(cur)
            cur = self._parent[cur]
        return list(reversed(out))

    def path_names(self, nid: str) -> str:
        return " / ".join(self._name[x] for x in self.path(nid))

    def exists(self, nid: str) -> bool:
        return nid in self._parent


@dataclass
class LeafMapping:
    """一个旧叶子类在新版中的去向。"""
    old_id: str
    relation: str          # one_to_one / rename / move / merge / split
    cardinality: str       # one_to_one / many_to_one / one_to_many
    new_ids: List[str]
    rule_index: int
    # 合并组里的兄弟旧类 (仅 merge)
    merge_partners: List[str] = field(default_factory=list)


@dataclass
class MappingResult:
    """规则解析的完整结果。"""
    mappings: Dict[str, LeafMapping]
    new_sources: Dict[str, List[str]]          # 新叶子 -> 来源旧叶子
    issues: List[dict]                          # 矛盾/覆盖问题
    edges: List[dict]                           # 供关系图使用的边
    relation_stats: Dict[str, int]

    @property
    def split_old_ids(self) -> List[str]:
        return [o for o, m in self.mappings.items() if m.cardinality == CARD_1N]

    @property
    def merge_new_ids(self) -> List[str]:
        return sorted({m.new_ids[0] for m in self.mappings.values()
                       if m.cardinality == CARD_N1})


def _issue(level: str, code: str, message: str, **extra) -> dict:
    d = {"level": level, "code": code, "message": message}
    d.update(extra)
    return d


def _classify_11(rule_type: str, old_id: str, new_id: str,
                 old_tax: Taxonomy, new_tax: Taxonomy) -> str:
    """区分一对一的三种业务语义: 纯一对一 / 改名 / 挪位置。"""
    name_changed = old_tax.name(old_id) != new_tax.name(new_id)
    old_parent, new_parent = old_tax.parent(old_id), new_tax.parent(new_id)
    # 父节点都按各自树里的父节点名称比较 (id 在两套体系里不同)
    moved = (
        old_parent is not None and new_parent is not None
        and old_tax.name(old_parent) != new_tax.name(new_parent)
    )
    if moved:
        return "move"
    if name_changed:
        return "rename"
    return rule_type if rule_type in ("one_to_one", "rename", "move") else "one_to_one"


def resolve_mappings(old_tax: Taxonomy, new_tax: Taxonomy,
                     rules: List[dict]) -> MappingResult:
    """把改版规则解析成逐旧类的叶子映射, 并做全部一致性校验。

    校验覆盖:
      1. 规则类型合法、字段齐全;
      2. 引用的旧/新类在对应类目树中真实存在且为叶子;
      3. 同一旧类被多条规则重复声明 (改版说明自相矛盾);
      4. 同一个新类被多个非合并规则争抢 (去向矛盾);
      5. 合并组里的旧类又在别处单独出现;
      6. 旧叶子全部有去向、新叶子全部有来源 (改版说明不完整)。
    """
    issues: List[dict] = []
    mappings: Dict[str, LeafMapping] = {}
    new_claim: Dict[str, Tuple[int, str]] = {}   # new_id -> (rule idx, 规则类型)
    merge_groups: List[Tuple[int, List[str], str]] = []
    valid_types = {"one_to_one", "rename", "move", "merge", "split"}

    for idx, rule in enumerate(rules):
        rtype = rule.get("type")
        if rtype not in valid_types:
            issues.append(_issue("error", "bad_rule_type",
                                 f"第{idx}条规则类型 {rtype!r} 非法", rule_index=idx))
            continue

        if rtype in ("one_to_one", "rename", "move"):
            old_id, new_id = rule.get("old"), rule.get("new")
            if old_id is None or new_id is None:
                issues.append(_issue("error", "missing_field",
                                     f"第{idx}条 {rtype} 规则缺少 old/new 字段",
                                     rule_index=idx))
                continue
            if not _check_leaf(old_id, old_tax, "旧", idx, issues):
                continue
            if not _check_leaf(new_id, new_tax, "新", idx, issues):
                continue
            if old_id in mappings:
                issues.append(_issue("error", "duplicate_old",
                                     f"旧类 {old_id} 被第{mappings[old_id].rule_index}条"
                                     f"和第{idx}条规则重复声明", rule_index=idx,
                                     old_id=old_id))
                continue
            rel = _classify_11(rtype, old_id, new_id, old_tax, new_tax)
            mappings[old_id] = LeafMapping(old_id, rel, CARD_11, [new_id], idx)
            _claim_new(new_id, idx, rtype, new_claim, issues)

        elif rtype == "merge":
            olds, new_id = rule.get("olds"), rule.get("new")
            if not olds or not isinstance(olds, list) or new_id is None:
                issues.append(_issue("error", "missing_field",
                                     f"第{idx}条 merge 规则缺少 olds/new 字段",
                                     rule_index=idx))
                continue
            bad = False
            for o in olds:
                if not _check_leaf(o, old_tax, "旧", idx, issues):
                    bad = True
            if not _check_leaf(new_id, new_tax, "新", idx, issues):
                bad = True
            if bad:
                continue
            if len(set(olds)) != len(olds):
                issues.append(_issue("error", "dup_in_merge",
                                     f"第{idx}条 merge 规则的 olds 内部有重复",
                                     rule_index=idx))
            for o in olds:
                if o in mappings:
                    issues.append(_issue("error", "duplicate_old",
                                         f"旧类 {o} 已在第{mappings[o].rule_index}条规则"
                                         f"出现, 又出现在第{idx}条 merge 中",
                                         rule_index=idx, old_id=o))
                    bad = True
            if bad:
                continue
            merge_groups.append((idx, olds, new_id))
            _claim_new(new_id, idx, "merge", new_claim, issues)

        else:  # split
            old_id, news = rule.get("old"), rule.get("news")
            if old_id is None or not news or not isinstance(news, list):
                issues.append(_issue("error", "missing_field",
                                     f"第{idx}条 split 规则缺少 old/news 字段",
                                     rule_index=idx))
                continue
            if not _check_leaf(old_id, old_tax, "旧", idx, issues):
                continue
            bad = False
            for nw in news:
                if not _check_leaf(nw, new_tax, "新", idx, issues):
                    bad = True
            if bad:
                continue
            if len(set(news)) != len(news):
                issues.append(_issue("error", "dup_in_split",
                                     f"第{idx}条 split 规则的 news 内部有重复",
                                     rule_index=idx))
            if old_id in mappings:
                issues.append(_issue("error", "duplicate_old",
                                     f"旧类 {old_id} 被第{mappings[old_id].rule_index}条"
                                     f"和第{idx}条规则重复声明", rule_index=idx,
                                     old_id=old_id))
                continue
            mappings[old_id] = LeafMapping(old_id, "split", CARD_1N, list(news), idx)
            for nw in news:
                _claim_new(nw, idx, "split", new_claim, issues)

    # 落地合并组 (通过全部校验后才写入, 保证矛盾数据不产生半截映射)
    for idx, olds, new_id in merge_groups:
        for o in olds:
            partners = [x for x in olds if x != o]
            mappings[o] = LeafMapping(o, "merge", CARD_N1, [new_id], idx, partners)

    # 覆盖完整性
    old_leaves = set(old_tax.leaves)
    for o in sorted(old_leaves - set(mappings)):
        issues.append(_issue("warning", "old_unmapped",
                             f"旧叶子类 {o} ({old_tax.path_names(o)}) 在改版说明中没有去向"))
    for nw in sorted(set(new_tax.leaves) - set(new_claim)):
        issues.append(_issue("warning", "new_uncovered",
                             f"新叶子类 {nw} ({new_tax.path_names(nw)}) 没有任何旧类映射过来"))

    new_sources: Dict[str, List[str]] = {nw: [] for nw in new_tax.leaves}
    for o, m in mappings.items():
        for nw in m.new_ids:
            new_sources.setdefault(nw, []).append(o)

    edges = _build_edges(mappings, old_tax, new_tax)
    stats: Dict[str, int] = {}
    for m in mappings.values():
        stats[m.relation] = stats.get(m.relation, 0) + 1

    return MappingResult(mappings, new_sources, issues, edges, stats)


def _check_leaf(nid: str, tax: Taxonomy, side: str, idx: int,
                issues: List[dict]) -> bool:
    if not tax.exists(nid):
        issues.append(_issue("error", "unknown_id",
                             f"第{idx}条规则引用了不存在的{side}类 {nid}",
                             rule_index=idx))
        return False
    if tax._children.get(nid):
        issues.append(_issue("error", "not_leaf",
                             f"第{idx}条规则引用的{side}类 {nid} 不是叶子类, 规则只能落到叶子",
                             rule_index=idx))
        return False
    return True


def _claim_new(new_id: str, idx: int, rtype: str,
               new_claim: Dict[str, Tuple[int, str]], issues: List[dict]) -> None:
    """检测新类争抢: 两个独立规则 (非同一 merge 组) 不能声明同一个新叶子。"""
    if new_id in new_claim:
        prev_idx, prev_type = new_claim[new_id]
        if prev_idx == idx:
            return  # 同一条 merge/split 规则内部的多个来源, 合法
        issues.append(_issue("error", "conflicting_new",
                             f"新类 {new_id} 同时被第{prev_idx}条({prev_type})和"
                             f"第{idx}条({rtype})规则声明, 去向矛盾",
                             rule_index=idx, new_id=new_id))
    else:
        new_claim[new_id] = (idx, rtype)


def _build_edges(mappings: Dict[str, LeafMapping],
                 old_tax: Taxonomy, new_tax: Taxonomy) -> List[dict]:
    edges, seen = [], set()
    for o, m in mappings.items():
        for nw in m.new_ids:
            key = (o, nw)
            if key in seen:
                continue
            seen.add(key)
            edges.append({
                "old": o, "new": nw,
                "old_name": old_tax.name(o), "new_name": new_tax.name(nw),
                "old_path": old_tax.path_names(o), "new_path": new_tax.path_names(nw),
                "relation": m.relation, "cardinality": m.cardinality,
            })
    return edges


def load_rules(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
