#!/usr/bin/env python3
"""
Run a small ShapeNet ablation sweep on a curated high-IoU subset.

Subset rule:
- read shapenet_output/shapenet/good_iou_gt_0_4_summary.json
- exclude Skateboard
- keep top-K entries per category by the source IoU
- optionally cap the total number of (model, query) pairs using a round-robin schedule across categories

The evaluation logic mirrors scripts/batch_eval_simple.py for ShapeNet:
segment_mesh -> load face2label -> remap GT through subdivision parent map -> compute IoU.
"""

import argparse
import copy
import gc
import json
import logging
import multiprocessing as _mp
import os
import resource
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

try:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = min(8192, hard) if hard != resource.RLIM_INFINITY else 8192
    if soft < target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
except Exception:
    pass

try:
    _mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

from tqdm import tqdm

SAMESH_DIR = Path("/home/pjh/samesh")
DEFAULT_SHAPENET_DIR = Path.home() / "dataset" / "SHAPENET_MESHES_TEST"
DEFAULT_SUMMARY_JSON = SAMESH_DIR / "shapenet_output/shapenet/good_iou_gt_0_4_summary.json"
DEFAULT_CONFIG_PATH = SAMESH_DIR / "configs/mesh_shapenet_segmentation.yaml"
DEFAULT_OUTPUT_ROOT = SAMESH_DIR / "outputs/shapenet_ablations_lite"
SCRIPT_DIR = SAMESH_DIR / "scripts"

sys.path.insert(0, str(SAMESH_DIR / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

from shapenet_openvocab_api import OpenVocabularyDataset

torch = None
OmegaConf = None
resolve_sam_device = None
segment_mesh = None


ABLATIONS: Dict[str, Dict] = {
    "no_sdf_norm_render": {
        "description": "只保留 matte 渲染输入，去掉 sdf 和 norms 渲染。",
        "overrides": {
            "sam_mesh.use_modes": ["matte"],
        },
    },
    "no_adaptive_no_multiview_filter": {
        "description": "关闭 face2label 自适应过滤，并关闭多视角一致性删面。",
        "overrides": {
            "sam_mesh.use_adaptive_threshold": False,
            "sam_mesh.min_views_for_face": 1,
            "sam_mesh.min_effective_views_before_min_views_filter": None,
            "sam_mesh.min_views_relax_when_effective_views_scarce": True,
        },
    },
    "no_smooth": {
        "description": "跳过 smooth 阶段，其余后处理保持配置默认。",
        "overrides": {
            "sam_mesh.enable_smooth": False,
        },
    },
    "no_community_fusion": {
        "description": "关闭 lift 内 Leiden 标签社区融合，并关闭后续 3D 标签融合/统一。",
        "overrides": {
            "sam_mesh.enable_label_community_fusion": False,
            "sam_mesh.enable_3d_label_merge": False,
        },
    },
    "no_morphology_auto_smooth": {
        "description": "同时关闭膨胀/腐蚀与 smooth 的自动直方图阈值。",
        "overrides": {
            "sam_mesh.use_dilation": False,
            "sam_mesh.use_erosion": False,
            "sam_mesh.auto_smoothing_thresholds_enabled": False,
        },
    },
}


def safe_query_name(query_term: str) -> str:
    name = (query_term or "").strip().lower().replace(" ", "_")
    for ch in ["/", "\\", ":", "*", "?", "\"", "<", ">", "|"]:
        name = name.replace(ch, "_")
    return name or "empty_query"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON)
    parser.add_argument("--dataset-dir", type=Path, default=Path(os.environ.get("SAMESH_DATASET_DIR", DEFAULT_SHAPENET_DIR)))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--max-total-entries",
        type=int,
        default=40,
        help="在各类 top-k 之后，再按轮询从各类各取 1 条，直到总条数达到该上限。<=0 表示不截断。",
    )
    parser.add_argument("--exclude-category", action="append", default=["Skateboard"])
    parser.add_argument("--categories", type=str, default=None, help="逗号分隔的类别白名单，例如 Airplane,Chair")
    parser.add_argument("--ablation", action="append", choices=sorted(ABLATIONS), help="可重复；默认运行全部消融")
    parser.add_argument("--limit", type=int, default=None, help="调试用：最多运行多少个 model/prompt 组合")
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true", help="只写出选中子集和实验 manifest，不运行分割")
    return parser.parse_args()


def apply_overrides(config, overrides: Dict[str, object]):
    config = copy.deepcopy(config)
    for key, value in overrides.items():
        OmegaConf.update(config, key, value, merge=False, force_add=True)
    return config


def load_selected_entries(
    summary_json: Path,
    top_k: int,
    exclude_categories: Iterable[str],
    categories_only: Optional[Set[str]],
) -> Dict[str, List[Dict]]:
    with summary_json.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    excluded = {c.strip() for c in exclude_categories if c and c.strip()}
    selected: Dict[str, List[Dict]] = {}
    for category, data in sorted(summary.get("categories", {}).items()):
        if category in excluded:
            continue
        if categories_only is not None and category not in categories_only:
            continue
        entries = list(data.get("entries", []))
        entries = [
            {
                "category": category,
                "model_id": str(e["model_id"]),
                "query_term": str(e.get("prompt", e.get("query_term"))),
                "source_iou": float(e["iou"]),
            }
            for e in entries
            if e.get("model_id") and e.get("iou") is not None and (e.get("prompt") or e.get("query_term"))
        ]
        entries.sort(key=lambda e: e["source_iou"], reverse=True)
        selected[category] = entries[: max(0, top_k)]
    return selected


def cap_entries_round_robin(
    selected_by_category: Dict[str, List[Dict]],
    max_total: int,
) -> Dict[str, List[Dict]]:
    """
    Fair-ish downsampling: repeatedly take the next-best unused entry from each category in sorted order.

    This avoids biasing toward categories that happen to have more high-IoU pairs in the summary file.
    """
    if max_total <= 0:
        return selected_by_category

    buckets = {cat: list(entries) for cat, entries in selected_by_category.items() if entries}
    cursors = {cat: 0 for cat in buckets}
    out: Dict[str, List[Dict]] = {cat: [] for cat in buckets}
    total = 0
    while total < max_total:
        progressed = False
        for cat in sorted(buckets.keys()):
            if total >= max_total:
                break
            i = cursors[cat]
            if i < len(buckets[cat]):
                out[cat].append(buckets[cat][i])
                cursors[cat] = i + 1
                total += 1
                progressed = True
        if not progressed:
            break
    # remove empty keys for cleaner manifest
    return {cat: entries for cat, entries in out.items() if entries}


def get_mesh_path(dataset: OpenVocabularyDataset, model_id: str) -> Optional[Path]:
    mesh_path = dataset.get_mesh_path(model_id)
    return Path(mesh_path) if mesh_path is not None else None


def evaluate_single_combination(
    dataset: OpenVocabularyDataset,
    config,
    model_id: str,
    query_term: str,
    text_prompt: str,
    mesh_path: Path,
    category: str,
    source_iou: float,
    logger: logging.Logger,
    sam_cuda_idx: Optional[int] = None,
) -> Optional[Dict]:
    try:
        start_time = time.time()
        gt_faces_original = dataset.get_ground_truth(model_id, query_term)
        if not gt_faces_original:
            logger.warning("skip %s/%s: empty GT", model_id, query_term)
            return None

        run_config = copy.deepcopy(config)
        query_dirname = safe_query_name(query_term)
        run_output_dir = Path(config.output) / model_id / query_dirname
        run_config.output = str(run_output_dir)

        mesh_result = segment_mesh(
            str(mesh_path),
            run_config,
            visualize=False,
            text_prompt=text_prompt,
        )
        del mesh_result
        gc.collect()
        if torch.cuda.is_available():
            if sam_cuda_idx is not None:
                with torch.cuda.device(sam_cuda_idx):
                    torch.cuda.empty_cache()
            else:
                torch.cuda.empty_cache()

        result_dir = run_output_dir / mesh_path.stem
        face2label_file = result_dir / f"{mesh_path.stem}_face2label.json"
        if not face2label_file.exists():
            logger.error("%s/%s: missing face2label.json", model_id, query_term)
            return None

        with face2label_file.open("r", encoding="utf-8") as f:
            face2label = json.load(f)

        predicted_faces = {int(fid) for fid in face2label.keys()}
        gt_faces_eval = {int(fid) for fid in gt_faces_original}
        eval_space = "original_mesh"

        parent_map_file = result_dir / f"{mesh_path.stem}_subdivision_parent_face_map.json"
        if parent_map_file.exists():
            try:
                with parent_map_file.open("r", encoding="utf-8") as f:
                    parent_map = json.load(f)
                n_sub_faces = len(parent_map)
                predicted_faces = {fid for fid in predicted_faces if 0 <= fid < n_sub_faces}
                gt_faces_original_set = {int(fid) for fid in gt_faces_original}
                gt_faces_eval = {
                    sub_fid
                    for sub_fid, orig_fid in enumerate(parent_map)
                    if int(orig_fid) in gt_faces_original_set
                }
                eval_space = "subdivided_mesh"
            except Exception as remap_err:
                logger.warning("%s/%s: parent-map remap failed: %s", model_id, query_term, remap_err)

        intersection = predicted_faces & gt_faces_eval
        union = predicted_faces | gt_faces_eval
        precision = len(intersection) / len(predicted_faces) if predicted_faces else 0.0
        recall = len(intersection) / len(gt_faces_eval) if gt_faces_eval else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        iou = len(intersection) / len(union) if union else 0.0

        return {
            "category": category,
            "model_id": model_id,
            "query_term": query_term,
            "text_prompt": text_prompt,
            "source_iou": source_iou,
            "result_dir": str(result_dir),
            "face2label_file": str(face2label_file),
            "eval_space": eval_space,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": iou,
            "num_pred_faces": len(predicted_faces),
            "num_gt_faces": len(gt_faces_eval),
            "num_gt_faces_original": len(gt_faces_original),
            "status": "SUCCESS",
            "time_seconds": round(time.time() - start_time, 2),
            "error": None,
        }
    except Exception as exc:
        logger.error("%s/%s: error - %s", model_id, query_term, exc)
        logger.debug("traceback:\n%s", traceback.format_exc())
        return {
            "category": category,
            "model_id": model_id,
            "query_term": query_term,
            "text_prompt": text_prompt,
            "source_iou": source_iou,
            "result_dir": None,
            "face2label_file": None,
            "eval_space": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "iou": None,
            "num_pred_faces": None,
            "num_gt_faces": None,
            "num_gt_faces_original": None,
            "status": "ERROR",
            "time_seconds": None,
            "error": str(exc),
        }


def save_results(results: List[Dict], output_dir: Path, logger: logging.Logger):
    output_dir.mkdir(parents=True, exist_ok=True)
    json_file = output_dir / "batch_eval_results.json"
    with json_file.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": datetime.now().isoformat(),
                "total_results": len(results),
                "results": results,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
        f.write("\n")

    csv_file = output_dir / "batch_eval_results.csv"
    fields = [
        "category",
        "model_id",
        "query_term",
        "text_prompt",
        "source_iou",
        "precision",
        "recall",
        "f1",
        "iou",
        "num_pred_faces",
        "num_gt_faces",
        "status",
        "time_seconds",
        "error",
    ]
    with csv_file.open("w", encoding="utf-8") as f:
        f.write(",".join(fields) + "\n")
        for r in results:
            row = [str(r.get(field, "") if r.get(field, "") is not None else "") for field in fields]
            f.write(",".join(cell.replace(",", " ") for cell in row) + "\n")

    checkpoint_file = output_dir / "batch_eval_checkpoint.json"
    with checkpoint_file.open("w", encoding="utf-8") as f:
        json.dump({"results": results}, f, indent=2, ensure_ascii=False)
        f.write("\n")
    logger.info("saved results to %s", output_dir)


def summarize_ablation(ablation_output_dir: Path) -> Dict:
    categories = {}
    all_success = []
    for result_file in sorted((ablation_output_dir / "batch_eval_results").glob("*/batch_eval_results.json")):
        category = result_file.parent.name
        with result_file.open("r", encoding="utf-8") as f:
            results = json.load(f).get("results", [])
        success = [r for r in results if r.get("status") == "SUCCESS" and isinstance(r.get("iou"), (int, float))]
        categories[category] = {
            "total_results": len(results),
            "success_results": len(success),
            "average_iou": sum(float(r["iou"]) for r in success) / len(success) if success else None,
        }
        all_success.extend(success)
    return {
        "total_success_results": len(all_success),
        "micro_average_iou": sum(float(r["iou"]) for r in all_success) / len(all_success) if all_success else None,
        "categories": categories,
    }


def main():
    global torch, OmegaConf, resolve_sam_device, segment_mesh

    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(args.output_root / "ablation_log.txt", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    logger = logging.getLogger(__name__)

    categories_only = None
    if args.categories:
        categories_only = {c.strip() for c in args.categories.split(",") if c.strip()}

    selected_by_category = load_selected_entries(
        args.summary_json,
        top_k=args.top_k,
        exclude_categories=args.exclude_category,
        categories_only=categories_only,
    )
    if args.max_total_entries and args.max_total_entries > 0:
        selected_by_category = cap_entries_round_robin(selected_by_category, args.max_total_entries)
    selected_entries = [entry for entries in selected_by_category.values() for entry in entries]
    if args.limit is not None:
        selected_entries = selected_entries[: args.limit]

    manifest = {
        "timestamp": datetime.now().isoformat(),
        "summary_json": str(args.summary_json),
        "dataset_dir": str(args.dataset_dir),
        "config": str(args.config),
        "top_k": args.top_k,
        "max_total_entries": args.max_total_entries,
        "exclude_category": args.exclude_category,
        "total_selected_entries": len(selected_entries),
        "selected_by_category": selected_by_category,
        "ablations": {name: ABLATIONS[name] for name in (args.ablation or sorted(ABLATIONS))},
    }
    manifest_file = args.output_root / "selected_subset_manifest.json"
    with manifest_file.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")
    logger.info("wrote manifest: %s", manifest_file)

    if args.dry_run:
        logger.info("dry-run enabled; not running segmentation")
        return

    import torch as _torch
    from omegaconf import OmegaConf as _OmegaConf
    from samesh.models.sam_mesh import resolve_sam_device as _resolve_sam_device
    from samesh.models.sam_mesh import segment_mesh as _segment_mesh

    torch = _torch
    OmegaConf = _OmegaConf
    resolve_sam_device = _resolve_sam_device
    segment_mesh = _segment_mesh

    dataset = OpenVocabularyDataset(str(args.dataset_dir))
    base_mesh_config = OmegaConf.load(str(args.config))
    sam_device = resolve_sam_device(base_mesh_config)
    sam_cuda_idx: Optional[int] = None
    if torch.cuda.is_available() and isinstance(sam_device, str) and sam_device.startswith("cuda:"):
        try:
            sam_cuda_idx = int(sam_device.split(":", 1)[1])
        except ValueError:
            sam_cuda_idx = None
        else:
            torch.cuda.set_device(sam_cuda_idx)
            logger.info("aligned torch CUDA device with SAM: %s", sam_device)

    ablation_names = args.ablation or sorted(ABLATIONS)
    for ablation_name in ablation_names:
        ablation = ABLATIONS[ablation_name]
        ablation_root = args.output_root / ablation_name
        batch_root = ablation_root / "batch_eval_results"
        segmentation_root = ablation_root / "mesh_segmentation_output"
        batch_root.mkdir(parents=True, exist_ok=True)
        segmentation_root.mkdir(parents=True, exist_ok=True)

        mesh_config = apply_overrides(base_mesh_config, ablation["overrides"])
        logger.info("=" * 80)
        logger.info("ablation: %s - %s", ablation_name, ablation["description"])
        logger.info("overrides: %s", ablation["overrides"])
        logger.info("=" * 80)

        for category in sorted({entry["category"] for entry in selected_entries}):
            cat_entries = [entry for entry in selected_entries if entry["category"] == category]
            if not cat_entries:
                continue
            cat_batch_output_dir = batch_root / category
            cat_segmentation_output_dir = segmentation_root / category
            cat_batch_output_dir.mkdir(parents=True, exist_ok=True)
            cat_segmentation_output_dir.mkdir(parents=True, exist_ok=True)

            checkpoint_file = cat_batch_output_dir / "batch_eval_checkpoint.json"
            results: List[Dict] = []
            completed = set()
            if args.skip_existing and checkpoint_file.exists():
                try:
                    with checkpoint_file.open("r", encoding="utf-8") as f:
                        results = json.load(f).get("results", [])
                    completed = {(r["model_id"], r["query_term"]) for r in results}
                    logger.info("[%s/%s] loaded %d completed results", ablation_name, category, len(completed))
                except Exception as exc:
                    logger.warning("[%s/%s] failed to load checkpoint: %s", ablation_name, category, exc)
                    results = []
                    completed = set()

            mesh_config.output = str(cat_segmentation_output_dir)
            for entry in tqdm(cat_entries, desc=f"{ablation_name}/{category}"):
                model_id = entry["model_id"]
                query_term = entry["query_term"]
                prompt_template = str(ablation.get("prompt_template", "{query_term}"))
                text_prompt = prompt_template.format(
                    category=category,
                    query_term=query_term,
                    model_id=model_id,
                )
                if (model_id, query_term) in completed:
                    continue
                mesh_path = get_mesh_path(dataset, model_id)
                if mesh_path is None or not mesh_path.exists():
                    logger.warning("[%s/%s] skip %s: mesh missing", ablation_name, category, model_id)
                    continue
                result = evaluate_single_combination(
                    dataset=dataset,
                    config=mesh_config,
                    model_id=model_id,
                    query_term=query_term,
                    text_prompt=text_prompt,
                    mesh_path=mesh_path,
                    category=category,
                    source_iou=float(entry["source_iou"]),
                    logger=logger,
                    sam_cuda_idx=sam_cuda_idx,
                )
                if result is not None:
                    result["ablation"] = ablation_name
                    results.append(result)
                    if len(results) % 10 == 0:
                        save_results(results, cat_batch_output_dir, logger)
                gc.collect()
                if torch.cuda.is_available():
                    if sam_cuda_idx is not None:
                        with torch.cuda.device(sam_cuda_idx):
                            torch.cuda.empty_cache()
                            torch.cuda.synchronize()
                    else:
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()

            save_results(results, cat_batch_output_dir, logger)

        summary = summarize_ablation(ablation_root)
        summary_file = ablation_root / "ablation_summary.json"
        with summary_file.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
            f.write("\n")
        logger.info("[%s] wrote summary: %s", ablation_name, summary_file)


if __name__ == "__main__":
    main()
