"""一键流水线: 造数 -> 规则解析 -> 旧模型 -> 标注转换 -> 新模型训练 -> 同口径评测。

产物全部写到 out_dir 下, 供 report 模块生成页面:
  models/        各模型 .npz
  outputs/       转换结果、评测结果、验收指标 (JSON/npz)
  report/        静态页面 (index.html + report_data.js)
"""
from __future__ import annotations

import json
import os
import shutil
import time
from typing import Dict, Optional

import numpy as np

from . import evaluate as ev
from . import synthetic
from .convert import (REVIEW_THRESHOLD, ConversionResult, SplitResolver,
                      convert_labels, one_hot_attrs, project_old_proba)
from .taxonomy import CARD_1N, MappingResult, Taxonomy, resolve_mappings
from .train import TrainConfig, train_new_models, train_old_model


def _mkdirs(out_dir: str) -> Dict[str, str]:
    dirs = {name: os.path.join(out_dir, name)
            for name in ("models", "outputs", "report")}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    return dirs


def _relation_label(code: str) -> str:
    return {
        "one_to_one": "一对一", "rename": "改名", "move": "挪位置",
        "merge": "多合一", "split": "一拆多",
    }.get(code, code)


def run(data_dir: str, out_dir: str, *, n_images: int = 240_000,
        regenerate: bool = True, cfg: Optional[TrainConfig] = None,
        threshold: float = REVIEW_THRESHOLD, verbose: bool = True) -> dict:
    cfg = cfg or TrainConfig()
    dirs = _mkdirs(out_dir)
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:7.1f}s] {msg}") if verbose else None

    # 1. 仿真数据 ---------------------------------------------------------------
    if regenerate or not os.path.exists(os.path.join(data_dir, "meta.json")):
        log("生成仿真数据 ...")
        ds = synthetic.generate(data_dir, n_images=n_images)
    else:
        log("加载已有仿真数据 ...")
        ds = synthetic.load_dataset(data_dir)
    old_tax = Taxonomy.load(os.path.join(data_dir, "old_taxonomy.json"))
    new_tax = Taxonomy.load(os.path.join(data_dir, "new_taxonomy.json"))
    with open(os.path.join(data_dir, "rules.json"), encoding="utf-8") as f:
        rules = json.load(f)

    # 2. 规则解析与矛盾检测 ------------------------------------------------------
    log("解析类目改版规则 ...")
    mapping = resolve_mappings(old_tax, new_tax, rules)
    n_error = sum(1 for i in mapping.issues if i["level"] == "error")
    log(f"关系统计: {mapping.relation_stats}; 矛盾/问题 {len(mapping.issues)} 条 "
        f"(error {n_error})")
    with open(os.path.join(dirs["outputs"], "mapping_issues.json"), "w",
              encoding="utf-8") as f:
        json.dump({"issues": mapping.issues,
                   "relation_stats": mapping.relation_stats}, f,
                  ensure_ascii=False, indent=1)

    # 3. 旧模型训练 (旧类目) ----------------------------------------------------
    log("训练旧类目模型 ...")
    old_clf = train_old_model(
        ds.features, ds.old_record, ds.train_mask,
        n_old=len(ds.old_ids), cfg=cfg)
    old_clf.save(os.path.join(dirs["models"], "old_model.npz"))
    old_proba = old_clf.predict_proba(ds.features)

    # 4. 标注转换 + 一拆多半自动归类 --------------------------------------------
    log("训练拆分归类器并转换历史标注 ...")
    resolver = SplitResolver(
        mapping, ds.old_ids, ds.new_ids,
        attr_arity=ds.meta["attr_arity"], feature_dim=ds.features.shape[1],
        threshold=threshold)
    attrs_oh = one_hot_attrs(ds.attrs, ds.meta["attr_arity"])
    resolver.fit(ds.features, attrs_oh, old_proba,
                 ds.human_new, ds.old_record)
    conv = convert_labels(mapping, ds.old_ids, ds.new_ids, ds,
                          old_proba, resolver)
    log(f"转换完成: 人工复核 {conv.n_review} 张 ({conv.review_rate:.2%}), "
        f"未训练家族 {len(resolver.fallback_families)} 个")

    # 人工队列兜底标签: 用归类器的最高概率猜测 (使全量训练可进行),
    # 同时保留 need_review 标记, 验收时单独量化这部分的错误率
    auto_label_filled = conv.auto_label.copy()
    fallback_pred = np.full(ds.n_images, -1, dtype=np.int32)
    for old_id, m in mapping.mappings.items():
        if m.cardinality != CARD_1N:
            continue
        oi = resolver.old_index[old_id]
        sub_new_idx = [resolver.new_index[nw] for nw in m.new_ids]
        fam = (ds.old_record == oi) & conv.need_review
        if not fam.any():
            continue
        x = resolver._build_x(ds.features[fam], attrs_oh[fam],
                              old_proba[fam], oi)
        local_pred, _ = resolver.resolve_family(old_id, x)
        rows = np.where(fam)[0]
        for r, lp in zip(rows, local_pred):
            if lp >= 0:
                fallback_pred[r] = sub_new_idx[int(lp)]
                auto_label_filled[r] = sub_new_idx[int(lp)]
            # 未训练家族: lp=-1, 保持 -1, 这部分不进 new_auto 训练集

    np.savez_compressed(
        os.path.join(dirs["outputs"], "conversion.npz"),
        auto_label=conv.auto_label, auto_label_filled=auto_label_filled,
        confidence=conv.confidence, need_review=conv.need_review,
        fallback_pred=fallback_pred)
    with open(os.path.join(dirs["outputs"], "family_stats.json"), "w",
              encoding="utf-8") as f:
        json.dump({"families": conv.family_stats,
                   "trained": resolver.trained_families,
                   "fallback": resolver.fallback_families,
                   "threshold": threshold}, f, ensure_ascii=False, indent=1)

    # 5. 新模型四方案训练 -------------------------------------------------------
    log("训练四组新类目模型 ...")
    models = train_new_models(
        ds.features, ds.new_true, ds.human_new, ds.train_mask,
        auto_label_filled, conv.confidence, conv.need_review,
        n_new=len(ds.new_ids), cfg=cfg)
    for name, clf in models.items():
        clf.save(os.path.join(dirs["models"], f"{name}.npz"))

    # 6. 同口径评测 -------------------------------------------------------------
    log("同口径评测 ...")
    test_idx = np.where(ds.is_test)[0]
    x_test, y_test = ds.features[test_idx], ds.new_true[test_idx]
    old_projected = project_old_proba(
        old_clf.predict_proba(x_test), mapping, ds.old_ids, ds.new_ids)

    probas = {"old_projected": old_projected}
    for name, clf in models.items():
        probas[name] = clf.predict_proba(x_test)

    evals = {name: ev.evaluate(p, y_test, mapping, ds.new_ids)
             for name, p in probas.items()}
    with open(os.path.join(dirs["outputs"], "evaluations.json"), "w",
              encoding="utf-8") as f:
        json.dump(evals, f, ensure_ascii=False)

    # 7. 验收指标 ---------------------------------------------------------------
    acceptance = _acceptance(ds, conv, mapping, resolver, auto_label_filled,
                             evals, old_tax, new_tax)
    with open(os.path.join(dirs["outputs"], "acceptance.json"), "w",
              encoding="utf-8") as f:
        json.dump(acceptance, f, ensure_ascii=False, indent=1)
    log("验收指标已写入 outputs/acceptance.json")

    # 8. 页面数据 ---------------------------------------------------------------
    summary = {
        "n_images": ds.n_images,
        "n_old": len(ds.old_ids), "n_new": len(ds.new_ids),
        "n_test": int(ds.is_test.sum()),
        "n_human": int((ds.human_new >= 0).sum()),
        "relation_stats": {k: v for k, v in mapping.relation_stats.items()},
        "relation_labels": {k: _relation_label(k) for k in mapping.relation_stats},
        "n_issues": len(mapping.issues), "n_issues_error": n_error,
        "elapsed_sec": round(time.time() - t0, 1),
        "train_sizes": {
            "old_projected": int(ds.train_mask.sum()),
            **{name: int(getattr(clf, "n_train", ds.train_mask.sum()))
               for name, clf in models.items()}},
    }
    _write_report_bundle(dirs["report"], ds, old_tax, new_tax,
                         mapping, conv, evals, acceptance, summary)
    log(f"完成, 报告: {os.path.join(dirs['report'], 'index.html')}")
    return {"acceptance": acceptance, "summary": summary,
            "evaluations": evals, "mapping": mapping,
            "conversion": conv}


# --------------------------------------------------------------------------- 验收
def _acceptance(ds, conv: ConversionResult, mapping: MappingResult,
                resolver: SplitResolver, auto_label_filled: np.ndarray,
                evals: dict, old_tax: Taxonomy, new_tax: Taxonomy) -> dict:
    human_mask = ds.human_new >= 0
    y_human = ds.human_new[human_mask]

    # (a) 自动归类在人工重标子集上的准确率 (只看拆分家族, 且人工标签属于该家族)
    split_old_set = {resolver.old_index[o] for o in mapping.split_old_ids}
    fam_rows = np.where(human_mask & np.isin(ds.old_record,
                                             list(split_old_set)))[0]
    auto_pred = conv.auto_label[fam_rows]
    truth = ds.human_new[fam_rows]
    valid = auto_pred >= 0
    auto_acc = float((auto_pred[valid] == truth[valid]).mean()) if valid.any() else None

    # 同口径基线: 不看图片, 在家族内按均匀概率猜 (期望 1/k)
    baseline_hits, baseline_total = 0, 0
    for old_id in mapping.split_old_ids:
        oi = resolver.old_index[old_id]
        k = len(mapping.mappings[old_id].new_ids)
        rows = fam_rows[ds.old_record[fam_rows] == oi]
        baseline_total += len(rows)
        baseline_hits += int(len(rows) / k)
    uniform_baseline = baseline_hits / max(baseline_total, 1)

    # 自动标签整体 (含确定型) 在人工重标上的准确率
    all_valid = conv.auto_label[human_mask] >= 0
    overall_auto_acc = float(
        (conv.auto_label[human_mask][all_valid]
         == y_human[all_valid]).mean()) if all_valid.any() else None

    # 人工队列兜底猜测的错误率 (测试集金标准)
    test = ds.is_test
    rev_test = test & conv.need_review
    if rev_test.any():
        fb = auto_label_filled[rev_test]
        ok = fb >= 0
        fallback_error = float(
            (fb[ok] != ds.new_true[rev_test][ok]).mean()) if ok.any() else None
    else:
        fallback_error = None

    # 人工复核比例
    review_rate = conv.review_rate
    split_imgs = int(ds.is_split_img.sum())
    split_review = int(conv.need_review[ds.is_split_img].sum())

    # 模型对比要点
    def ov(name):
        return evals[name]["overall"]

    model_compare = {name: {
        "accuracy": e["overall"]["accuracy"],
        "macro_f1": e["overall"]["macro_f1"],
        "drop_splits_effective_acc": e["drop_splits"]["effective_accuracy"],
        "drop_splits_kept_acc": e["drop_splits"]["kept_accuracy"],
        "drop_splits_coverage": e["drop_splits"]["coverage"],
    } for name, e in evals.items()}

    # 自动转换噪声的影响: new_auto vs new_human vs new_mix vs oracle
    auto_noise = {
        "new_auto_minus_human_macro_f1":
            ov("new_auto")["macro_f1"] - ov("new_human")["macro_f1"],
        "new_auto_minus_human_accuracy":
            ov("new_auto")["accuracy"] - ov("new_human")["accuracy"],
        "oracle_minus_auto_macro_f1":
            ov("new_oracle")["macro_f1"] - ov("new_auto")["macro_f1"],
        "mix_minus_auto_macro_f1":
            ov("new_mix")["macro_f1"] - ov("new_auto")["macro_f1"],
    }

    # 自动转换标签本身的错误率 (训练集金标准对照)
    train = ds.train_mask
    filled_ok = train & (auto_label_filled >= 0)
    converted_label_error = float(
        (auto_label_filled[filled_ok] != ds.new_true[filled_ok]).mean())

    return {
        "resolver": {
            "auto_accuracy_on_human_split": auto_acc,
            "uniform_guess_baseline": uniform_baseline,
            "lift_vs_baseline": (auto_acc - uniform_baseline)
            if auto_acc is not None else None,
            "overall_auto_accuracy_on_human": overall_auto_acc,
            "n_evaluated_split_human": int(valid.sum()),
            "trained_families": len(resolver.trained_families),
            "fallback_families": len(resolver.fallback_families),
        },
        "review": {
            "review_rate_all": review_rate,
            "n_review": conv.n_review,
            "split_review_rate": split_review / max(split_imgs, 1),
            "fallback_guess_error_on_test": fallback_error,
        },
        "converted_label_error_on_train": converted_label_error,
        "model_compare": model_compare,
        "auto_noise_impact": auto_noise,
    }


# --------------------------------------------------------------------------- 报告数据
def _write_report_bundle(report_dir, ds, old_tax: Taxonomy,
                         new_tax: Taxonomy, mapping: MappingResult,
                         conv: ConversionResult, evals: dict,
                         acceptance: dict, summary: dict) -> None:
    # 关系图节点/边
    old_nodes = [{"id": n["id"], "name": n["name"],
                  "path": old_tax.path_names(n["id"]),
                  "is_leaf": n["id"] in set(old_tax.leaves)}
                 for n in old_tax.nodes]
    new_nodes = [{"id": n["id"], "name": n["name"],
                  "path": new_tax.path_names(n["id"]),
                  "is_leaf": n["id"] in set(new_tax.leaves)}
                 for n in new_tax.nodes]

    # 每新类转换情况
    per_new = []
    for row in conv.per_class:
        per_new.append({
            "new_id": row["new_id"],
            "new_name": new_tax.name(row["new_id"]),
            "new_path": new_tax.path_names(row["new_id"]),
            "sources": mapping.new_sources.get(row["new_id"], []),
            "source_names": [old_tax.name(o)
                             for o in mapping.new_sources.get(row["new_id"], [])],
            "n_auto": row["n_auto"],
            "n_review_candidate": row["n_review_candidate"],
            "mean_conf": row["mean_conf"],
            "support_in_test": next(
                (pc["support"] for pc in
                 evals["new_oracle"]["per_class"]
                 if pc["new_id"] == row["new_id"]), 0),
        })

    bundle = {
        "summary": summary,
        "issues": mapping.issues,
        "edges": mapping.edges,
        "old_nodes": old_nodes,
        "new_nodes": new_nodes,
        "family_stats": conv.family_stats,
        "per_new_class": per_new,
        "evaluations": evals,
        "acceptance": acceptance,
        "model_display": {
            "old_projected": "旧模型(投影到新类目)",
            "new_human": "新模型·仅人工重标",
            "new_auto": "新模型·全量自动转换",
            "new_mix": "新模型·自动+人工混合",
            "new_oracle": "新模型·金标准上限",
        },
    }
    with open(os.path.join(report_dir, "report_data.js"), "w",
              encoding="utf-8") as f:
        f.write("window.REPORT_DATA = ")
        json.dump(bundle, f, ensure_ascii=False)
        f.write(";\n")
    # 页面模板与数据文件同目录, 双击即可打开
    template = os.path.join(os.path.dirname(__file__), "report", "index.html")
    shutil.copyfile(template, os.path.join(report_dir, "index.html"))
