"""矛盾检测演示: 基于仿真数据的类目树, 手工构造一份前后矛盾的改版说明。

运行: python -m taxonomy.demo_issues --data-dir data
展示: 重复声明、新类争抢、引用不存在/非叶子类、覆盖缺失等问题的检出。
"""
from __future__ import annotations

import argparse

from .taxonomy import Taxonomy, resolve_mappings


def build_broken_rules(old_tax: Taxonomy, new_tax: Taxonomy):
    old_leaves = old_tax.leaves
    new_leaves = new_tax.leaves
    old_groups = [n["id"] for n in old_tax.nodes
                  if n.get("parent") == "L0"]
    return [
        # 1) 正常一对一
        {"type": "one_to_one", "old": old_leaves[0], "new": new_leaves[0]},
        # 2) 同一个旧类被两条规则重复声明 (自相矛盾)
        {"type": "rename", "old": old_leaves[1], "new": new_leaves[1]},
        {"type": "move", "old": old_leaves[1], "new": new_leaves[2]},
        # 3) 两个独立规则争抢同一个新类
        {"type": "one_to_one", "old": old_leaves[2], "new": new_leaves[3]},
        {"type": "one_to_one", "old": old_leaves[3], "new": new_leaves[3]},
        # 4) 引用不存在的类
        {"type": "rename", "old": old_leaves[4], "new": "NEW_999999"},
        # 5) 引用非叶子节点 (大类 id)
        {"type": "one_to_one", "old": old_groups[0], "new": new_leaves[4]},
        # 6) 非法规则类型 / 缺字段
        {"type": "frozen", "old": old_leaves[5]},
        {"type": "merge", "olds": [old_leaves[6]]},
        # 7) 合法合并, 但其中一个旧类又在上面单独出现 (old_leaves[2])
        {"type": "merge", "olds": [old_leaves[2], old_leaves[7]],
         "new": new_leaves[5]},
        # 8) 合法拆分 (其余旧类故意不写, 触发 old_unmapped/new_uncovered)
        {"type": "split", "old": old_leaves[8],
         "news": [new_leaves[6], new_leaves[7]]},
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="改版说明矛盾检测演示")
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()
    old_tax = Taxonomy.load(f"{args.data_dir}/old_taxonomy.json")
    new_tax = Taxonomy.load(f"{args.data_dir}/new_taxonomy.json")
    rules = build_broken_rules(old_tax, new_tax)
    res = resolve_mappings(old_tax, new_tax, rules)

    print(f"共 {len(rules)} 条规则, 检出 {len(res.issues)} 个问题:\n")
    for i in res.issues:
        mark = "❌ error " if i["level"] == "error" else "⚠️  warning"
        print(f"{mark} [{i['code']}] {i['message']}")
    n_err = sum(1 for i in res.issues if i["level"] == "error")
    print(f"\n错误 {n_err} 个, 警告 {len(res.issues) - n_err} 个")
    print("错误级问题存在时, 流水线应阻断并退回业务方修订改版说明。")


if __name__ == "__main__":
    main()
