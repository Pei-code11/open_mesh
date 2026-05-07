#!/usr/bin/env python3
"""
从已有 ShapeNet batch_eval_results 与 mesh 产物重算面积加权 IoU (IoU_A / mIoU_A)。

逻辑与 scripts/batch_eval_shapenet_ablation_top20.py 中 evaluate_single_combination 一致：
- 预测集合 P：face2label 的键（细分面 id），并按 parent_map 长度裁剪；
- GT 集合 G：OpenVocabularyDataset.get_ground_truth + subdivision_parent_face_map 映射到细分面。

细分网格几何：若 result_dir 下存在 {model_id}_segmented.{glb|ply|obj} 则优先加载；
否则从数据集中 {model_id}.off 用与 segment_mesh 相同的 read_mesh(norm=True) 与
_subdivide_large_faces_with_parent_map（参数来自 yaml）重建，并校验 parent_map 与磁盘一致。

输出汇总 JSON：按 ShapeNet 类（category）的 macro mIoU_A、按 query_term 的 macro mIoU_A，
以及全局 macro / micro（面积池化）IoU_A。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import trimesh
from trimesh.base import Trimesh

SAMESH_DIR = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SAMESH_DIR / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

from omegaconf import OmegaConf  # noqa: E402
from shapenet_openvocab_api import OpenVocabularyDataset  # noqa: E402
from samesh.data.loaders import read_mesh  # noqa: E402


def _subdivide_large_faces_with_parent_map(
    tmesh: Trimesh,
    max_area_ratio: float = 4.0,
    max_rounds: int = 3,
) -> tuple[Trimesh, np.ndarray]:
    """
    与 samesh.models.sam_mesh._subdivide_large_faces_with_parent_map 保持一致，
    避免本脚本 import sam_mesh（会拉起 torch/SAM，启动极慢）。
    """
    if tmesh is None or len(tmesh.faces) == 0:
        return tmesh, np.array([], dtype=np.int64)

    vertices = np.asarray(tmesh.vertices, dtype=np.float64)
    faces = np.asarray(tmesh.faces, dtype=np.int64)
    parent_face = np.arange(len(faces), dtype=np.int64)

    rounds = max(0, int(max_rounds))
    ratio = float(max(max_area_ratio, 1.0))
    if rounds == 0:
        return tmesh, parent_face

    for _ in range(rounds):
        mesh_iter = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        area_faces = np.asarray(mesh_iter.area_faces, dtype=np.float64)
        if area_faces.size == 0:
            break
        median_area = float(np.median(area_faces))
        if median_area <= 0:
            break
        threshold = median_area * ratio
        large_mask = area_faces > threshold
        if not np.any(large_mask):
            break

        new_vertices = vertices.tolist()
        new_faces: list[list[int]] = []
        new_parent: list[int] = []
        midpoint_cache: dict[tuple[int, int], int] = {}

        def midpoint_idx(i: int, j: int) -> int:
            key = (i, j) if i < j else (j, i)
            if key in midpoint_cache:
                return midpoint_cache[key]
            v = (vertices[key[0]] + vertices[key[1]]) * 0.5
            idx = len(new_vertices)
            new_vertices.append(v.tolist())
            midpoint_cache[key] = idx
            return idx

        for f_idx, face in enumerate(faces):
            a, b, c = int(face[0]), int(face[1]), int(face[2])
            if not large_mask[f_idx]:
                new_faces.append([a, b, c])
                new_parent.append(int(parent_face[f_idx]))
                continue

            ab = midpoint_idx(a, b)
            bc = midpoint_idx(b, c)
            ca = midpoint_idx(c, a)
            children = (
                [a, ab, ca],
                [ab, b, bc],
                [ca, bc, c],
                [ab, bc, ca],
            )
            p = int(parent_face[f_idx])
            for child in children:
                new_faces.append(child)
                new_parent.append(p)

        vertices = np.asarray(new_vertices, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.int64)
        parent_face = np.asarray(new_parent, dtype=np.int64)

    subdivided = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    return subdivided, parent_face


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--results-root",
        type=Path,
        default=SAMESH_DIR / "outputs/shapenet/batch_eval_results",
        help="含 */batch_eval_results.json 的目录",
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
        help="用于 pre_subdivide 参数（须与跑 batch 时一致）",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=SAMESH_DIR / "outputs/shapenet/miou_area_summary.json",
    )
    p.add_argument(
        "--strict-parent-check",
        action="store_true",
        help="若 True，重建的 parent_map 与 JSON 不完全一致则跳过该条",
    )
    p.add_argument(
        "--write-csv",
        action="store_true",
        help="在 --output 同目录写出 by_category / by_query 两个 CSV",
    )
    return p.parse_args()


def _normalize_query(q: str) -> str:
    return (q or "").strip().lower()


def _load_subdivided_mesh_and_areas(
    model_id: str,
    dataset: OpenVocabularyDataset,
    result_dir: Path,
    mesh_cfg: Any,
    saved_parent: List[int],
    strict_parent_check: bool,
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """返回 area_faces (n_faces,) 或 (None, error_reason)。"""
    exts = ("glb", "ply", "obj", "stl")
    segmented = None
    for ext in exts:
        cand = result_dir / f"{model_id}_segmented.{ext}"
        if cand.is_file():
            segmented = cand
            break
    if segmented is not None:
        mesh = read_mesh(segmented, norm=False, process=False)
        if mesh is None:
            return None, f"failed_load_segmented:{segmented}"
        areas = np.asarray(mesh.area_faces, dtype=np.float64)
        if len(areas) != len(saved_parent):
            return None, f"segmented_n_mismatch:{len(areas)}!={len(saved_parent)}"
        return areas, ""

    mesh_path = dataset.get_mesh_path(model_id)
    if mesh_path is None or not mesh_path.is_file():
        return None, "missing_dataset_mesh"

    tmesh = read_mesh(mesh_path, norm=True, process=True)
    if tmesh is None or len(tmesh.faces) == 0:
        return None, "empty_mesh_after_read"

    pre_sub = bool(mesh_cfg.sam_mesh.get("pre_subdivide_large_faces", False))
    if not pre_sub or not saved_parent:
        areas = np.asarray(tmesh.area_faces, dtype=np.float64)
        if len(areas) != len(saved_parent):
            return None, f"no_subdivide_but_len_mismatch:{len(areas)}!={len(saved_parent)}"
        return areas, ""

    ratio = float(mesh_cfg.sam_mesh.get("subdivide_large_face_max_area_ratio", 4.0))
    rounds = int(mesh_cfg.sam_mesh.get("subdivide_large_face_max_rounds", 3))
    sub_mesh, recon_parent = _subdivide_large_faces_with_parent_map(
        tmesh, max_area_ratio=ratio, max_rounds=rounds
    )
    saved = np.asarray(saved_parent, dtype=np.int64)
    if len(recon_parent) != len(saved):
        return None, f"recon_len_mismatch:{len(recon_parent)}!={len(saved)}"
    if strict_parent_check and not np.array_equal(recon_parent, saved):
        return None, "parent_map_mismatch_strict"
    # 非 strict 时仍用磁盘 parent 做 GT 映射；面积用重建网格（索引与枚举顺序一致）
    areas = np.asarray(sub_mesh.area_faces, dtype=np.float64)
    if len(areas) != len(saved):
        return None, "areas_len_mismatch"
    return areas, ""


def _pred_gt_sets(
    face2label: Dict[str, Any],
    gt_orig: Set[int],
    parent_map: Optional[List[int]],
) -> Tuple[Set[int], Set[int], str]:
    predicted = {int(fid) for fid in face2label.keys()}
    if parent_map:
        n_sub = len(parent_map)
        predicted = {fid for fid in predicted if 0 <= fid < n_sub}
        orig_set = {int(x) for x in gt_orig}
        gt_eval = {
            sub_fid
            for sub_fid, orig_fid in enumerate(parent_map)
            if int(orig_fid) in orig_set
        }
        return predicted, gt_eval, "subdivided_mesh"
    return predicted, {int(x) for x in gt_orig}, "original_mesh"


def _iou_area(predicted: Set[int], gt: Set[int], areas: np.ndarray) -> Tuple[float, float, float]:
    inter = predicted & gt
    uni = predicted | gt
    num = float(sum(areas[f] for f in inter)) if inter else 0.0
    den = float(sum(areas[f] for f in uni)) if uni else 0.0
    if den <= 0.0:
        return 0.0, num, den
    return num / den, num, den


def build_miou_area_summary(
    results_root: Path,
    dataset: OpenVocabularyDataset,
    mesh_cfg: Any,
    strict_parent_check: bool = False,
) -> Dict[str, Any]:
    """
    扫描 results_root/*/batch_eval_results.json，返回与主程序相同的汇总 dict
    （不含 timestamp；由调用方写入）。
    """
    per_file_rows: List[Dict[str, Any]] = []
    skipped: List[Dict[str, str]] = []

    for batch_json in sorted(results_root.glob("*/batch_eval_results.json")):
        category = batch_json.parent.name
        with batch_json.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        for rec in payload.get("results", []):
            if rec.get("status") != "SUCCESS":
                continue
            face_path = rec.get("face2label_file")
            if not face_path:
                skipped.append({"reason": "no_face2label", "category": category, "rec": str(rec.get("model_id"))})
                continue
            face_path = Path(face_path)
            result_dir = Path(rec["result_dir"]) if rec.get("result_dir") else face_path.parent
            model_id = str(rec["model_id"])
            query_term = str(rec.get("query_term", ""))

            try:
                with face_path.open("r", encoding="utf-8") as f:
                    face2label = json.load(f)
            except Exception as e:
                skipped.append({"reason": f"face2label_read:{e}", "model_id": model_id, "category": category})
                continue

            parent_map: Optional[List[int]] = None
            pmap_file = result_dir / f"{model_id}_subdivision_parent_face_map.json"
            if pmap_file.is_file():
                try:
                    with pmap_file.open("r", encoding="utf-8") as f:
                        parent_map = json.load(f)
                except Exception:
                    parent_map = None

            gt_orig = dataset.get_ground_truth(model_id, query_term)
            if not gt_orig:
                skipped.append({"reason": "empty_gt", "model_id": model_id, "query": query_term})
                continue

            if not parent_map:
                skipped.append({"reason": "missing_parent_map", "model_id": model_id, "category": category})
                continue

            areas, err = _load_subdivided_mesh_and_areas(
                model_id=model_id,
                dataset=dataset,
                result_dir=result_dir,
                mesh_cfg=mesh_cfg,
                saved_parent=parent_map,
                strict_parent_check=strict_parent_check,
            )
            if areas is None:
                skipped.append(
                    {
                        "reason": err or "no_areas",
                        "model_id": model_id,
                        "category": category,
                        "query": query_term,
                    }
                )
                continue

            predicted, gt_eval, eval_space = _pred_gt_sets(face2label, gt_orig, parent_map)
            iou_a, num_a, den_a = _iou_area(predicted, gt_eval, areas)
            iou_face = rec.get("iou")
            row = {
                "category": category,
                "model_id": model_id,
                "query_term": query_term,
                "query_key": _normalize_query(query_term),
                "eval_space": eval_space,
                "iou_face": float(iou_face) if isinstance(iou_face, (int, float)) else None,
                "iou_area": float(iou_a),
                "intersection_area": num_a,
                "union_area": den_a,
                "face2label_file": str(face_path),
            }
            per_file_rows.append(row)

    # 聚合：macro = 逐样本平均；micro = 面积池化
    def macro_mean(vals: List[float]) -> Optional[float]:
        return sum(vals) / len(vals) if vals else None

    by_category: Dict[str, Dict[str, Any]] = {}
    cat_vals: Dict[str, List[float]] = defaultdict(list)
    cat_nums: Dict[str, float] = defaultdict(float)
    cat_dens: Dict[str, float] = defaultdict(float)

    by_query: Dict[str, Dict[str, Any]] = {}
    q_vals: Dict[str, List[float]] = defaultdict(list)
    q_nums: Dict[str, float] = defaultdict(float)
    q_dens: Dict[str, float] = defaultdict(float)

    all_iou_a: List[float] = []
    global_num = 0.0
    global_den = 0.0

    for row in per_file_rows:
        v = row["iou_area"]
        c = row["category"]
        qk = row["query_key"] or row["query_term"]
        cat_vals[c].append(v)
        q_vals[qk].append(v)
        cat_nums[c] += row["intersection_area"]
        cat_dens[c] += row["union_area"]
        q_nums[qk] += row["intersection_area"]
        q_dens[qk] += row["union_area"]
        all_iou_a.append(v)
        global_num += row["intersection_area"]
        global_den += row["union_area"]

    for c, vals in sorted(cat_vals.items()):
        by_category[c] = {
            "miou_a_macro": macro_mean(vals),
            "miou_a_micro_area_pooled": (cat_nums[c] / cat_dens[c] if cat_dens[c] > 0 else None),
            "n_samples": len(vals),
        }
    for qk, vals in sorted(q_vals.items()):
        by_query[qk] = {
            "miou_a_macro": macro_mean(vals),
            "miou_a_micro_area_pooled": (q_nums[qk] / q_dens[qk] if q_dens[qk] > 0 else None),
            "n_samples": len(vals),
        }

    out: Dict[str, Any] = {
        "results_root": str(results_root),
        "n_computed": len(per_file_rows),
        "n_skipped": len(skipped),
        "global": {
            "miou_a_macro": macro_mean(all_iou_a),
            "miou_a_micro_area_pooled": (global_num / global_den if global_den > 0 else None),
        },
        "by_category": by_category,
        "by_query": by_query,
        "per_sample": per_file_rows,
        "skipped": skipped[:500],
    }
    if len(skipped) > 500:
        out["skipped_truncated_note"] = f"total_skipped={len(skipped)}, showing_first_500"
    return out


def write_miou_summary_artifacts(out: Dict[str, Any], output_json: Path, write_csv: bool) -> None:
    """写入 JSON，可选 by_category / by_query CSV。"""
    by_category = out["by_category"]
    by_query = out["by_query"]
    payload = dict(out)
    payload["timestamp"] = datetime.now().isoformat()

    output_json.parent.mkdir(parents=True, exist_ok=True)
    out_stem = output_json.with_suffix("")
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")

    if write_csv:
        cat_csv = Path(str(out_stem) + "_by_category.csv")
        q_csv = Path(str(out_stem) + "_by_query.csv")
        with cat_csv.open("w", encoding="utf-8") as f:
            f.write("category,miou_a_macro,miou_a_micro_area_pooled,n_samples\n")
            for c in sorted(by_category.keys()):
                d = by_category[c]
                f.write(
                    f"{c},{d['miou_a_macro']},{d['miou_a_micro_area_pooled']},{d['n_samples']}\n"
                )
        with q_csv.open("w", encoding="utf-8") as f:
            f.write("query_term,miou_a_macro,miou_a_micro_area_pooled,n_samples\n")
            for qk in sorted(by_query.keys()):
                d = by_query[qk]
                f.write(
                    f"{qk},{d['miou_a_macro']},{d['miou_a_micro_area_pooled']},{d['n_samples']}\n"
                )


def main() -> None:
    args = parse_args()
    mesh_cfg = OmegaConf.load(str(args.config))
    dataset = OpenVocabularyDataset(str(args.dataset_dir))
    out = build_miou_area_summary(
        results_root=args.results_root,
        dataset=dataset,
        mesh_cfg=mesh_cfg,
        strict_parent_check=args.strict_parent_check,
    )
    out["dataset_dir"] = str(args.dataset_dir)
    out["config"] = str(args.config)
    write_miou_summary_artifacts(out, args.output, args.write_csv)
    out_stem = args.output.with_suffix("")
    print(
        json.dumps(
            {
                "n_computed": out["n_computed"],
                "n_skipped": out["n_skipped"],
                "output": str(args.output),
                "csv": f"{out_stem}_by_category.csv" if args.write_csv else None,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
