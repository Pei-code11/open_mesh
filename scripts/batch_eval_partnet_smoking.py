#!/usr/bin/env python3
"""
Batch open-vocabulary evaluation for the curated PartNet v1_simple subset.

This script mirrors scripts/batch_eval_simple.py but uses:
- dataset: /home/pjh/dataset/v1_simple
- segmentation config: configs/mesh_partnet_segmentation.yaml
- output root: /home/pjh/samesh/output/partnet_smoking
"""

import argparse
import copy
import gc
import json
import logging
import multiprocessing as _mp
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import resource
import sys
import time
import traceback
from typing import Dict, List, Optional, Set

import pandas as pd
from omegaconf import OmegaConf
from tqdm import tqdm

try:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = min(8192, hard) if hard != resource.RLIM_INFINITY else 8192
    if soft < target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
except Exception:
    pass

# Must be set before importing torch / CUDA users.
try:
    _mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

import torch

SAMESH_DIR = Path("/home/pjh/samesh")
DATASET_DIR = Path("/home/pjh/dataset/v1_simple")
MODELS_DIR = DATASET_DIR / "models"
MESH_CONFIG_PATH = SAMESH_DIR / "configs/mesh_partnet_segmentation.yaml"
BATCH_CONFIG_PATH = SAMESH_DIR / "scripts/batch_eval_config.yaml"
OUTPUT_ROOT = SAMESH_DIR / "output/partnet_smoking"
BATCH_OUTPUT_DIR = OUTPUT_ROOT / "batch_eval_results"
SEGMENTATION_OUTPUT_DIR = OUTPUT_ROOT / "mesh_segmentation_output"

sys.path.insert(0, str(SAMESH_DIR / "src"))

from samesh.models.sam_mesh import resolve_sam_device, segment_mesh


class PartNetSimpleDataset:
    """Adapter for /home/pjh/dataset/v1_simple."""

    def __init__(self, dataset_dir: Path):
        self.dataset_dir = Path(dataset_dir)
        self.models_dir = self.dataset_dir / "models"
        self.dataset_info = {"samples": self._build_samples()}
        self._word_to_faces_cache: Dict[str, Dict[str, Set[int]]] = {}

    def _build_samples(self) -> List[Dict]:
        samples: List[Dict] = []
        if not self.models_dir.exists():
            return samples

        for category_dir in sorted(p for p in self.models_dir.iterdir() if p.is_dir()):
            category = category_dir.name
            for model_dir in sorted(p for p in category_dir.iterdir() if p.is_dir()):
                mesh_path = model_dir / "mesh.obj"
                gt_path = model_dir / "word_to_faces.json"
                if not mesh_path.exists() or not gt_path.exists():
                    continue

                metadata_path = model_dir / "metadata.json"
                metadata = {}
                if metadata_path.exists():
                    try:
                        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                    except Exception:
                        metadata = {}

                model_id = str(metadata.get("model_id") or model_dir.name)
                samples.append(
                    {
                        "model_id": model_id,
                        "category": str(metadata.get("category") or category),
                        "complexity_level": "all",
                        "model_dir": str(model_dir),
                        "mesh_file": "mesh.obj",
                    }
                )
        return samples

    def _sample_dir(self, model_id: str) -> Optional[Path]:
        for sample in self.dataset_info.get("samples", []):
            if sample["model_id"] == model_id:
                return Path(sample["model_dir"])
        return None

    def _load_word_to_faces(self, model_id: str) -> Dict[str, Set[int]]:
        if model_id in self._word_to_faces_cache:
            return self._word_to_faces_cache[model_id]

        sample_dir = self._sample_dir(model_id)
        if sample_dir is None:
            self._word_to_faces_cache[model_id] = {}
            return {}

        gt_path = sample_dir / "word_to_faces.json"
        with gt_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)

        mapping = raw.get("word_to_faces", raw)
        parsed: Dict[str, Set[int]] = {}
        for query, faces in mapping.items():
            if not isinstance(faces, list):
                continue
            face_set = {int(fid) for fid in faces}
            if face_set:
                parsed[str(query)] = face_set

        self._word_to_faces_cache[model_id] = parsed
        return parsed

    def get_ground_truth(self, model_id: str, query_term: str) -> Set[int]:
        return set(self._load_word_to_faces(model_id).get(query_term, set()))

    def get_tag_vocabulary(self, model_id: str) -> List[str]:
        return sorted(self._load_word_to_faces(model_id).keys())

    def get_all_vocabulary(self, model_id: str) -> List[str]:
        return self.get_tag_vocabulary(model_id)

    def get_mesh_path(self, model_id: str) -> Optional[Path]:
        sample_dir = self._sample_dir(model_id)
        if sample_dir is None:
            return None
        mesh_path = sample_dir / "mesh.obj"
        return mesh_path if mesh_path.exists() else None


def safe_query_name(query_term: str) -> str:
    name = (query_term or "").strip().lower().replace(" ", "_")
    for ch in ["/", "\\", ":", "*", "?", "\"", "<", ">", "|"]:
        name = name.replace(ch, "_")
    return name or "empty_query"


def get_samples(dataset: PartNetSimpleDataset, complexity_filter: Optional[str] = None) -> List[Dict]:
    samples = dataset.dataset_info.get("samples", [])
    if complexity_filter is None or complexity_filter == "all":
        return samples
    if isinstance(complexity_filter, str):
        complexity_filter = [complexity_filter]
    if isinstance(complexity_filter, list):
        return [s for s in samples if s.get("complexity_level") in complexity_filter]
    return samples


def get_query_terms(dataset: PartNetSimpleDataset, model_id: str, use_tag_vocab_only: bool = True) -> List[str]:
    if use_tag_vocab_only:
        return dataset.get_tag_vocabulary(model_id)
    return dataset.get_all_vocabulary(model_id)


def evaluate_single_combination(
    dataset: PartNetSimpleDataset,
    config,
    model_id: str,
    query_term: str,
    mesh_path: Path,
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
            text_prompt=query_term,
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
                gt_faces_eval = {
                    sub_fid
                    for sub_fid, orig_fid in enumerate(parent_map)
                    if int(orig_fid) in gt_faces_original
                }
                eval_space = "subdivided_mesh"
            except Exception as remap_err:
                logger.warning(
                    "%s/%s: failed to remap GT to subdivided space, using original faces: %s",
                    model_id,
                    query_term,
                    remap_err,
                )

        intersection = predicted_faces & gt_faces_eval
        union = predicted_faces | gt_faces_eval
        precision = len(intersection) / len(predicted_faces) if predicted_faces else 0.0
        recall = len(intersection) / len(gt_faces_eval) if gt_faces_eval else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        iou = len(intersection) / len(union) if union else 0.0

        return {
            "model_id": model_id,
            "category": next((s["category"] for s in dataset.dataset_info["samples"] if s["model_id"] == model_id), None),
            "query_term": query_term,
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
            "model_id": model_id,
            "category": next((s["category"] for s in dataset.dataset_info["samples"] if s["model_id"] == model_id), None),
            "query_term": query_term,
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
    if not results:
        logger.warning("no results to save")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)

    csv_file = output_dir / "batch_eval_results.csv"
    df.to_csv(csv_file, index=False, encoding="utf-8-sig")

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

    md_file = output_dir / "batch_eval_results.md"
    with md_file.open("w", encoding="utf-8") as f:
        f.write("# Batch evaluation results\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("| Category | Model ID | Query | Precision | Recall | F1 | IoU | Pred faces | GT faces | Status | Seconds |\n")
        f.write("|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|\n")
        for r in results:
            f.write(
                f"| {r.get('category')} | {r['model_id']} | {r['query_term']} | "
                f"{r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['iou']:.4f} | "
                f"{r['num_pred_faces']} | {r['num_gt_faces']} | {r['status']} | {r['time_seconds']} |\n"
                if r["status"] == "SUCCESS"
                else f"| {r.get('category')} | {r['model_id']} | {r['query_term']} | N/A | N/A | N/A | N/A | N/A | N/A | {r['status']} | N/A |\n"
            )

    checkpoint_file = output_dir / "batch_eval_checkpoint.json"
    with checkpoint_file.open("w", encoding="utf-8") as f:
        json.dump({"results": results}, f, indent=2, ensure_ascii=False)

    logger.info("saved results to %s", output_dir)


def print_statistics(results: List[Dict], logger: logging.Logger):
    if not results:
        logger.warning("no results to summarize")
        return

    df = pd.DataFrame(results)
    success_df = df[df["status"] == "SUCCESS"]
    logger.info("=" * 80)
    logger.info("total=%d success=%d failed=%d", len(results), len(success_df), len(results) - len(success_df))
    if len(success_df) > 0:
        logger.info("precision=%.4f", success_df["precision"].mean())
        logger.info("recall=%.4f", success_df["recall"].mean())
        logger.info("f1=%.4f", success_df["f1"].mean())
        logger.info("iou=%.4f", success_df["iou"].mean())
        logger.info("avg seconds=%.2f", success_df["time_seconds"].mean())
    logger.info("=" * 80)


def _allowed_categories(batch_config) -> Optional[Set[str]]:
    cats_env = (os.environ.get("SAMESH_BATCH_CATEGORIES") or "").strip()
    cats_cfg = batch_config.get("categories_only", None)
    if cats_env:
        return {c.strip() for c in cats_env.split(",") if c.strip()}
    if cats_cfg is None:
        return None
    if isinstance(cats_cfg, str):
        return {cats_cfg.strip()} if cats_cfg.strip() else None
    return {str(c).strip() for c in cats_cfg if str(c).strip()}


def batch_evaluate(batch_config):
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    BATCH_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SEGMENTATION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    log_file = OUTPUT_ROOT / "batch_eval_log.txt"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file, encoding="utf-8"), logging.StreamHandler()],
    )
    logger = logging.getLogger(__name__)

    logger.info("=" * 80)
    logger.info("PartNet smoking batch evaluation")
    logger.info("dataset: %s", DATASET_DIR)
    logger.info("mesh config: %s", MESH_CONFIG_PATH)
    logger.info("output root: %s", OUTPUT_ROOT)
    logger.info("=" * 80)

    dataset = PartNetSimpleDataset(DATASET_DIR)
    mesh_config = OmegaConf.load(str(MESH_CONFIG_PATH))
    mesh_config.output = str(SEGMENTATION_OUTPUT_DIR)

    sam_device = resolve_sam_device(mesh_config)
    sam_cuda_idx: Optional[int] = None
    if torch.cuda.is_available() and isinstance(sam_device, str) and sam_device.startswith("cuda:"):
        try:
            sam_cuda_idx = int(sam_device.split(":", 1)[1])
        except ValueError:
            sam_cuda_idx = None
        else:
            torch.cuda.set_device(sam_cuda_idx)
            logger.info("aligned torch CUDA device with SAM: %s", sam_device)

    all_samples = get_samples(dataset, batch_config.get("complexity_filter", "all"))
    start_idx = int(batch_config.get("start_model_index", 0) or 0)
    all_samples = all_samples[start_idx:]

    max_models_per_category = batch_config.get("max_models_per_category", None)
    if max_models_per_category is not None:
        max_models_per_category = int(max_models_per_category)
        if max_models_per_category > 0:
            selected = []
            counts = defaultdict(int)
            for sample in all_samples:
                category = sample.get("category", "unknown")
                if counts[category] < max_models_per_category:
                    selected.append(sample)
                    counts[category] += 1
            all_samples = selected
            logger.info("limited to at most %d models per category", max_models_per_category)

    if batch_config.get("max_models") and max_models_per_category is None:
        all_samples = all_samples[: int(batch_config.max_models)]

    model_ids_cfg = batch_config.get("model_ids", None)
    if model_ids_cfg:
        allowed_models = {str(mid) for mid in model_ids_cfg}
        all_samples = [s for s in all_samples if str(s["model_id"]) in allowed_models]

    samples_by_category: Dict[str, List[Dict]] = defaultdict(list)
    for sample in all_samples:
        samples_by_category[sample.get("category", "unknown")].append(sample)

    allow_categories = _allowed_categories(batch_config)
    if allow_categories:
        samples_by_category = {
            cat: samples
            for cat, samples in samples_by_category.items()
            if cat in allow_categories
        }
        logger.info("filtered categories: %s", sorted(allow_categories))

    query_terms_cfg = batch_config.get("query_terms", None)
    allowed_queries = {str(q) for q in query_terms_cfg} if query_terms_cfg else None

    logger.info("selected categories=%d models=%d", len(samples_by_category), sum(len(v) for v in samples_by_category.values()))

    for category, cat_samples in sorted(samples_by_category.items(), key=lambda item: item[0]):
        cat_batch_output_dir = BATCH_OUTPUT_DIR / category
        cat_segmentation_output_dir = SEGMENTATION_OUTPUT_DIR / category
        cat_batch_output_dir.mkdir(parents=True, exist_ok=True)
        cat_segmentation_output_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_file = cat_batch_output_dir / "batch_eval_checkpoint.json"
        results: List[Dict] = []
        completed = set()
        if batch_config.get("skip_existing", True) and checkpoint_file.exists():
            try:
                with checkpoint_file.open("r", encoding="utf-8") as f:
                    results = json.load(f).get("results", [])
                completed = {(r["model_id"], r["query_term"]) for r in results}
                logger.info("[%s] loaded checkpoint with %d completed items", category, len(completed))
            except Exception as exc:
                logger.warning("[%s] failed to load checkpoint: %s", category, exc)

        mesh_config.output = str(cat_segmentation_output_dir)

        for sample in tqdm(cat_samples, desc=f"[{category}] models"):
            model_id = sample["model_id"]
            mesh_path = dataset.get_mesh_path(model_id)
            if mesh_path is None or not mesh_path.exists():
                logger.warning("[%s] skip %s: missing mesh", category, model_id)
                continue

            query_terms = get_query_terms(dataset, model_id, batch_config.get("use_tag_vocab_only", True))
            if allowed_queries is not None:
                query_terms = [q for q in query_terms if q in allowed_queries]
            max_queries = batch_config.get("max_queries_per_model", None)
            if max_queries:
                query_terms = query_terms[: int(max_queries)]

            logger.info("[%s] model %s: %d queries", category, model_id, len(query_terms))
            for query_term in tqdm(query_terms, desc=f"  {model_id}", leave=False):
                if (model_id, query_term) in completed:
                    logger.info("[%s] skip completed %s/%s", category, model_id, query_term)
                    continue

                result = evaluate_single_combination(
                    dataset,
                    mesh_config,
                    model_id,
                    query_term,
                    mesh_path,
                    logger,
                    sam_cuda_idx=sam_cuda_idx,
                )
                if result:
                    results.append(result)
                    if len(results) % 10 == 0:
                        save_results(results, cat_batch_output_dir, logger)

                gc.collect()
                gc.collect()
                if torch.cuda.is_available() and sam_cuda_idx is not None:
                    with torch.cuda.device(sam_cuda_idx):
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                elif torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()

        save_results(results, cat_batch_output_dir, logger)
        print_statistics(results, logger)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate /home/pjh/dataset/v1_simple with ShapeNet mesh config.")
    parser.add_argument("--config", default=str(BATCH_CONFIG_PATH), help="Batch config YAML path.")
    parser.add_argument("--categories", nargs="*", help="Optional category filter overriding config categories_only.")
    parser.add_argument("--model-ids", nargs="*", help="Optional model ID filter overriding config model_ids.")
    parser.add_argument("--query-terms", nargs="*", help="Optional query filter overriding config query_terms.")
    parser.add_argument("--max-models-per-category", type=int, help="Override max_models_per_category.")
    parser.add_argument("--max-queries-per-model", type=int, help="Override max_queries_per_model.")
    parser.add_argument("--no-skip-existing", action="store_true", help="Re-run combinations even if checkpoint exists.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"missing batch config: {config_path}")
        sys.exit(1)

    batch_config = OmegaConf.load(str(config_path))
    if args.categories is not None:
        batch_config.categories_only = args.categories
    if args.model_ids is not None:
        batch_config.model_ids = args.model_ids
    if args.query_terms is not None:
        batch_config.query_terms = args.query_terms
    if args.max_models_per_category is not None:
        batch_config.max_models_per_category = args.max_models_per_category
    if args.max_queries_per_model is not None:
        batch_config.max_queries_per_model = args.max_queries_per_model
    if args.no_skip_existing:
        batch_config.skip_existing = False

    batch_evaluate(batch_config)
