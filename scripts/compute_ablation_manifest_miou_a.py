#!/usr/bin/env python3
"""
根据消融共用基准 selected_subset_manifest.json，统计：
- manifest 任务数；
- Full（outputs/shapenet/miou_area_summary.json）在 manifest 子集上可算 mIoU_A 的条数与均值；
- 各消融 batch_eval_results 在 manifest 子集上的 mIoU_A（与全量脚本一致，仅用 manifest 内键过滤）。

用法:
  python scripts/compute_ablation_manifest_miou_a.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

SAMESH_DIR = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SAMESH_DIR / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

from omegaconf import OmegaConf  # noqa: E402
from shapenet_openvocab_api import OpenVocabularyDataset  # noqa: E402

import compute_shapenet_miou_area as miou_area  # noqa: E402


def _manifest_keys(manifest: Dict[str, Any]) -> List[Tuple[str, str, str]]:
    keys: List[Tuple[str, str, str]] = []
    for _cat, entries in manifest.get("selected_by_category", {}).items():
        for e in entries:
            keys.append((str(e["category"]), str(e["model_id"]), str(e["query_term"])))
    return keys


def _key(r: Dict[str, Any]) -> Tuple[str, str, str]:
    return (str(r["category"]), str(r["model_id"]), str(r.get("query_term", "")))


def _mean(vals: List[float]) -> float | None:
    return sum(vals) / len(vals) if vals else None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--manifest",
        type=Path,
        default=SAMESH_DIR / "outputs/shapenet_ablations_lite/selected_subset_manifest.json",
    )
    p.add_argument(
        "--full-miou-json",
        type=Path,
        default=SAMESH_DIR / "outputs/shapenet/miou_area_summary.json",
    )
    p.add_argument(
        "--ablation-parent",
        type=Path,
        default=SAMESH_DIR / "outputs/shapenet_ablations_lite",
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
        "--output",
        type=Path,
        default=SAMESH_DIR / "outputs/shapenet_ablations_lite/ablation_common_benchmark_miou_a.json",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    manifest_keys = _manifest_keys(manifest)
    mset: Set[Tuple[str, str, str]] = set(manifest_keys)

    full_summ = json.loads(args.full_miou_json.read_text(encoding="utf-8"))
    full_by_key = {_key(r): float(r["iou_area"]) for r in full_summ.get("per_sample", [])}

    full_vals = [full_by_key[k] for k in manifest_keys if k in full_by_key]
    missing_full = [k for k in manifest_keys if k not in full_by_key]

    mesh_cfg = OmegaConf.load(str(args.config))
    dataset = OpenVocabularyDataset(str(args.dataset_dir))

    ablation_rows: List[Dict[str, Any]] = []
    ab_dirs = sorted(
        d
        for d in args.ablation_parent.iterdir()
        if d.is_dir() and (d / "batch_eval_results").is_dir()
    )
    for adir in ab_dirs:
        name = adir.name
        if name.startswith("."):
            continue
        ber = adir / "batch_eval_results"
        if not any(ber.glob("*/batch_eval_results.json")):
            continue
        summ = miou_area.build_miou_area_summary(ber, dataset, mesh_cfg, False)
        ab_map = {_key(r): float(r["iou_area"]) for r in summ.get("per_sample", [])}
        vals_man = [ab_map[k] for k in manifest_keys if k in ab_map]
        missing_ab = [k for k in manifest_keys if k not in ab_map]
        extra_ab = [k for k in ab_map.keys() if k not in mset]
        ablation_rows.append(
            {
                "variant": name,
                "n_manifest": len(manifest_keys),
                "n_in_manifest_with_result": len(vals_man),
                "miou_a_on_manifest": _mean(vals_man),
                "n_missing_vs_manifest": len(missing_ab),
                "n_extra_not_in_manifest": len(extra_ab),
            }
        )

    out: Dict[str, Any] = {
        "common_benchmark_file": str(args.manifest.resolve()),
        "common_benchmark_description": "消融脚本为所有变体使用同一任务池（selected_by_category 展开后的三元组列表）。",
        "n_tasks_in_manifest": len(manifest_keys),
        "full_method": {
            "miou_area_summary_source": str(args.full_miou_json.resolve()),
            "n_tasks_in_manifest_with_full_result": len(full_vals),
            "miou_a": _mean(full_vals),
            "missing_manifest_tasks_count": len(missing_full),
        },
        "ablations_on_manifest_subset": sorted(ablation_rows, key=lambda x: x["variant"]),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(json.dumps({"wrote": str(args.output), "manifest_tasks": len(manifest_keys), "full_covered": len(full_vals)}, indent=2))


if __name__ == "__main__":
    main()
