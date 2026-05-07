#!/usr/bin/env python3
"""
消融实验 mIoU_A 汇总：对 Full（主结果目录）与各 ablation 子目录分别调用 build_miou_area_summary，
生成论文用 CSV / LaTeX 表（默认仅报告 macro mIoU_A，与 4.5 建议一致）。

用法（仓库根目录）:
  python scripts/report_ablation_miou_a.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SAMESH_DIR = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SAMESH_DIR / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

from omegaconf import OmegaConf  # noqa: E402
from shapenet_openvocab_api import OpenVocabularyDataset  # noqa: E402

import compute_shapenet_miou_area as miou_area  # noqa: E402

# 与 batch_eval_shapenet_ablation_top20.ABLATIONS 描述对齐（论文表「移除项」列）
ABLATION_DESCRIPTION_ZH: Dict[str, str] = {
    "no_sdf_norm_render": "仅保留 matte 渲染输入，去掉 SDF 与法线渲染",
    "no_adaptive_no_multiview_filter": "关闭 face2label 自适应阈值与多视角一致性删面",
    "no_smooth": "跳过 smooth 阶段",
    "no_community_fusion": "关闭 lift 内 Leiden 社区融合与后续 3D 标签合并",
    "no_morphology_auto_smooth": "关闭膨胀/腐蚀与 smooth 的自动直方图阈值",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--full-results-root",
        type=Path,
        default=SAMESH_DIR / "outputs/shapenet/batch_eval_results",
        help="完整方法（Full）的 batch_eval_results 根目录",
    )
    p.add_argument(
        "--ablation-parent",
        type=Path,
        default=SAMESH_DIR / "outputs/shapenet_ablations_lite",
        help="各消融子目录的父路径（子目录须含 batch_eval_results/）",
    )
    p.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(os.environ.get("SAMESH_DATASET_DIR", Path.home() / "dataset" / "SHAPENET_MESHES_TEST")),
    )
    p.add_argument(
        "--config",
        type=Path,
        default=SAMESH_DIR / "configs/mesh_shapenet_segmentation.yaml",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=SAMESH_DIR / "outputs/shapenet_ablations_lite",
        help="写出 miou_a_ablation_paper.*",
    )
    return p.parse_args()


def _sample_key(row: Dict[str, Any]) -> Tuple[str, str, str]:
    return (str(row["category"]), str(row["model_id"]), str(row.get("query_term", "")))


def _iou_map_from_summary(summ: Dict[str, Any]) -> Dict[Tuple[str, str, str], float]:
    return { _sample_key(r): float(r["iou_area"]) for r in summ.get("per_sample", [])}


def _discover_ablation_dirs(parent: Path) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    if not parent.is_dir():
        return out
    for child in sorted(parent.iterdir()):
        if not child.is_dir():
            continue
        ber = child / "batch_eval_results"
        if ber.is_dir() and any(ber.glob("*/batch_eval_results.json")):
            out.append((child.name, ber))
    return out


def _escape_tex(s: str) -> str:
    return s.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%")


def main() -> None:
    args = parse_args()
    mesh_cfg = OmegaConf.load(str(args.config))
    dataset = OpenVocabularyDataset(str(args.dataset_dir))

    rows: List[Dict[str, Any]] = []
    full_summ: Optional[Dict[str, Any]] = None

    def run_one(label: str, key: str, results_root: Path, *, store_full: bool = False) -> Dict[str, Any]:
        summ = miou_area.build_miou_area_summary(
            results_root=results_root,
            dataset=dataset,
            mesh_cfg=mesh_cfg,
            strict_parent_check=False,
        )
        nonlocal full_summ
        if store_full:
            full_summ = summ
        g = summ["global"]
        row = {
            "row_key": key,
            "label": label,
            "results_root": str(results_root),
            "n_computed": summ["n_computed"],
            "n_skipped": summ["n_skipped"],
            "miou_a_macro": g["miou_a_macro"],
            "miou_a_micro_area_pooled": g["miou_a_micro_area_pooled"],
        }
        rows.append(row)
        return summ

    run_one("完整方法 (Full)", "full", args.full_results_root, store_full=True)
    ablation_summaries: Dict[str, Dict[str, Any]] = {}
    for name, ber in _discover_ablation_dirs(args.ablation_parent):
        desc = ABLATION_DESCRIPTION_ZH.get(name, name)
        ablation_summaries[name] = run_one(desc, name, ber)

    assert full_summ is not None
    full_iou_by_key = _iou_map_from_summary(full_summ)

    for r in rows:
        r["delta_vs_full_macro"] = None
        r["n_paired_vs_full"] = None
        r["miou_a_macro_full_on_paired"] = None
        r["miou_a_macro_variant_on_paired"] = None
        r["delta_paired_full_minus_variant"] = None

    if full_summ is not None:
        full_row = next(x for x in rows if x["row_key"] == "full")
        # 与「所有消融样本键的并集」配对，用于单独一行说明 Full 在子集上的 macro（若需）
        all_abl_keys: set[Tuple[str, str, str]] = set()
        for name, summ in ablation_summaries.items():
            all_abl_keys |= set(_iou_map_from_summary(summ).keys())
        paired_full_vals = [full_iou_by_key[k] for k in all_abl_keys if k in full_iou_by_key]
        full_row["miou_a_macro_on_ablation_key_union"] = (
            sum(paired_full_vals) / len(paired_full_vals) if paired_full_vals else None
        )
        full_row["n_ablation_key_union_covered_by_full"] = len(paired_full_vals)
        full_row["n_ablation_key_union"] = len(all_abl_keys)

    for r in rows:
        if r["row_key"] == "full":
            continue
        name = r["row_key"]
        summ = ablation_summaries.get(name)
        if not summ:
            continue
        abl_map = _iou_map_from_summary(summ)
        keys = sorted(abl_map.keys())
        paired_keys = [k for k in keys if k in full_iou_by_key]
        if not paired_keys:
            continue
        full_vals = [full_iou_by_key[k] for k in paired_keys]
        abl_vals = [abl_map[k] for k in paired_keys]
        mf = sum(full_vals) / len(full_vals)
        ma = sum(abl_vals) / len(abl_vals)
        r["n_paired_vs_full"] = len(paired_keys)
        r["miou_a_macro_full_on_paired"] = mf
        r["miou_a_macro_variant_on_paired"] = ma
        r["delta_paired_full_minus_variant"] = mf - ma
        r["delta_vs_full_macro"] = r["delta_paired_full_minus_variant"]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "miou_a_ablation_paper.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "full_results_root": str(args.full_results_root),
                "ablation_parent": str(args.ablation_parent),
                "dataset_dir": str(args.dataset_dir),
                "config": str(args.config),
                "rows": rows,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
        f.write("\n")

    csv_path = args.output_dir / "miou_a_ablation_paper_table.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "variant_key",
                "description_zh",
                "n_samples_variant_run",
                "miou_a_macro_variant_run",
                "miou_a_micro_variant_run",
                "n_paired_with_full_benchmark",
                "miou_a_macro_full_on_paired_tasks",
                "miou_a_macro_variant_on_paired_tasks",
                "delta_paired_full_minus_variant",
                "miou_a_macro_full_global_all_tasks",
                "full_on_ablation_key_union_macro",
                "n_ablation_key_union",
                "n_ablation_key_union_in_full",
            ]
        )
        full_row = next(x for x in rows if x["row_key"] == "full")
        for r in rows:
            w.writerow(
                [
                    r["row_key"],
                    r["label"],
                    r["n_computed"],
                    f"{r['miou_a_macro']:.6f}" if r["miou_a_macro"] is not None else "",
                    f"{r['miou_a_micro_area_pooled']:.6f}"
                    if r["miou_a_micro_area_pooled"] is not None
                    else "",
                    r.get("n_paired_vs_full") or "",
                    f"{r['miou_a_macro_full_on_paired']:.6f}"
                    if r.get("miou_a_macro_full_on_paired") is not None
                    else "",
                    f"{r['miou_a_macro_variant_on_paired']:.6f}"
                    if r.get("miou_a_macro_variant_on_paired") is not None
                    else "",
                    f"{r['delta_paired_full_minus_variant']:.6f}"
                    if r.get("delta_paired_full_minus_variant") is not None
                    else "",
                    f"{full_row['miou_a_macro']:.6f}"
                    if full_row.get("miou_a_macro") is not None
                    else "",
                    f"{full_row['miou_a_macro_on_ablation_key_union']:.6f}"
                    if full_row.get("miou_a_macro_on_ablation_key_union") is not None
                    else "",
                    full_row.get("n_ablation_key_union") or "",
                    full_row.get("n_ablation_key_union_covered_by_full") or "",
                ]
            )

    tex_path = args.output_dir / "miou_a_ablation_paper_table.tex"
    with tex_path.open("w", encoding="utf-8") as f:
        f.write("% 需 \\usepackage{booktabs}\n")
        f.write(
            "% 列含义：$m\\mathrm{IoU}_A^{\\mathrm{var}}$=该配置在自身运行样本上的 macro；"
            "$m\\mathrm{IoU}_A^{\\mathrm{full@}}$=完整方法在相同 (类,模型,query) 任务上的 macro；"
            "$\\Delta$=后者减前者（正表示去掉模块后变差）。Full 首行为全基准集 macro。\n"
        )
        f.write("\\begin{tabular}{lccc}\n")
        f.write("\\toprule\n")
        f.write(
            "Variant & $m\\mathrm{IoU}_A^{\\mathrm{var}}$ & "
            "$m\\mathrm{IoU}_A^{\\mathrm{full@}}$ & $\\Delta$ \\\\\n"
        )
        f.write("\\midrule\n")
        for r in rows:
            key = r["row_key"]
            if key == "full":
                name = "\\textbf{Full}"
                m_var = r["miou_a_macro"]
                macro_var = "--" if m_var is None else f"{float(m_var):.3f}"
                f_at = r.get("miou_a_macro_on_ablation_key_union")
                macro_fat = "--" if f_at is None else f"{float(f_at):.3f}"
                f.write(f"{name} & {macro_var} & {macro_fat} & -- \\\\\n")
            else:
                name = _escape_tex(key)
                mv = r.get("miou_a_macro_variant_on_paired")
                mf = r.get("miou_a_macro_full_on_paired")
                dlt = r.get("delta_paired_full_minus_variant")
                s_var = "--" if mv is None else f"{float(mv):.3f}"
                s_full = "--" if mf is None else f"{float(mf):.3f}"
                s_dlt = "--" if dlt is None else f"{float(dlt):+.3f}"
                f.write(f"{name} & {s_var} & {s_full} & {s_dlt} \\\\\n")
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")

    print(json.dumps({"wrote": [str(json_path), str(csv_path), str(tex_path)]}, indent=2))


if __name__ == "__main__":
    main()
