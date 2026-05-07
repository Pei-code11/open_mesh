#!/usr/bin/env python3
"""Batch open-vocabulary evaluation for PartObjaverse-Tiny.

Dataset expected at /home/pjh/dataset/PartObjaverse-Tiny with:
  - PartObjaverse-Tiny_mesh/{uid}.glb
  - PartObjaverse-Tiny_semantic_gt/{uid}.npy
  - PartObjaverse-Tiny_semantic.json

Outputs are written under /home/pjh/samesh/output_toy by default.
"""

import argparse
import copy
import gc
import json
import logging
import multiprocessing as _mp
import os
import re
import resource
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np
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

try:
    _mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

import torch

SAMESH_DIR = Path("/home/pjh/samesh")
DEFAULT_DATASET_DIR = Path("/home/pjh/dataset/PartObjaverse-Tiny")
DEFAULT_MESH_CONFIG_PATH = SAMESH_DIR / "configs/mesh_partnet_segmentation.yaml"
DEFAULT_OUTPUT_ROOT = SAMESH_DIR / "output_toy"

sys.path.insert(0, str(SAMESH_DIR / "src"))

from samesh.models.sam_mesh import resolve_sam_device, segment_mesh


def safe_name(text: str) -> str:
    text = (text or "").strip().lower().replace(" ", "_")
    text = re.sub(r"[^a-zA-Z0-9_.-]+", "_", text)
    return text or "empty_query"


class PartObjaverseTinyDataset:
    def __init__(self, dataset_dir: Path):
        self.dataset_dir = Path(dataset_dir)
        self.mesh_dir = self.dataset_dir / "PartObjaverse-Tiny_mesh"
        self.gt_dir = self.dataset_dir / "PartObjaverse-Tiny_semantic_gt"
        self.semantic_json = self.dataset_dir / "PartObjaverse-Tiny_semantic.json"
        with self.semantic_json.open("r", encoding="utf-8") as f:
            raw = json.load(f)

        self.samples: List[Dict] = []
        self.uid_to_labels: Dict[str, List[str]] = {}
        self.uid_to_category: Dict[str, str] = {}
        for category, uid_map in raw.items():
            if not isinstance(uid_map, dict):
                continue
            for uid, labels in uid_map.items():
                mesh_path = self.mesh_dir / f"{uid}.glb"
                gt_path = self.gt_dir / f"{uid}.npy"
                if not mesh_path.exists() or not gt_path.exists():
                    continue
                labels = [str(x) for x in labels]
                self.uid_to_labels[uid] = labels
                self.uid_to_category[uid] = str(category)
                self.samples.append({"model_id": uid, "category": str(category), "mesh_path": str(mesh_path)})

        self.samples.sort(key=lambda x: (x["category"], x["model_id"]))
        self._gt_cache: Dict[str, np.ndarray] = {}

    def get_mesh_path(self, uid: str) -> Path:
        return self.mesh_dir / f"{uid}.glb"

    def get_query_terms(self, uid: str) -> List[str]:
        return self.uid_to_labels.get(uid, [])

    def get_ground_truth(self, uid: str, query: str) -> Set[int]:
        labels = self.uid_to_labels.get(uid, [])
        if query not in labels:
            return set()
        label_idx = labels.index(query)
        if uid not in self._gt_cache:
            self._gt_cache[uid] = np.load(self.gt_dir / f"{uid}.npy")
        arr = self._gt_cache[uid]
        return {int(i) for i in np.flatnonzero(arr == label_idx)}


def compute_metrics(predicted_faces: Set[int], gt_faces_original: Set[int], result_dir: Path, mesh_stem: str):
    gt_faces_eval = {int(fid) for fid in gt_faces_original}
    eval_space = "original_mesh"
    parent_map_file = result_dir / f"{mesh_stem}_subdivision_parent_face_map.json"
    if parent_map_file.exists():
        with parent_map_file.open("r", encoding="utf-8") as f:
            parent_map = json.load(f)
        n_sub_faces = len(parent_map)
        predicted_faces = {fid for fid in predicted_faces if 0 <= fid < n_sub_faces}
        gt_faces_eval = {
            sub_fid for sub_fid, orig_fid in enumerate(parent_map) if int(orig_fid) in gt_faces_original
        }
        eval_space = "subdivided_mesh"

    inter = predicted_faces & gt_faces_eval
    union = predicted_faces | gt_faces_eval
    precision = len(inter) / len(predicted_faces) if predicted_faces else 0.0
    recall = len(inter) / len(gt_faces_eval) if gt_faces_eval else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    iou = len(inter) / len(union) if union else 0.0
    return precision, recall, f1, iou, len(predicted_faces), len(gt_faces_eval), eval_space


def save_results(results: List[Dict], output_dir: Path, logger: logging.Logger):
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(output_dir / "batch_eval_results.csv", index=False, encoding="utf-8-sig")
    with (output_dir / "batch_eval_results.json").open("w", encoding="utf-8") as f:
        json.dump({"timestamp": datetime.now().isoformat(), "results": results}, f, indent=2, ensure_ascii=False)
    with (output_dir / "batch_eval_checkpoint.json").open("w", encoding="utf-8") as f:
        json.dump({"results": results}, f, indent=2, ensure_ascii=False)
    if len(df) and "status" in df:
        ok = df[df.status == "SUCCESS"]
        logger.info("saved %d results (%d success) to %s", len(df), len(ok), output_dir)
        if len(ok):
            logger.info("mean precision=%.4f recall=%.4f f1=%.4f iou=%.4f", ok.precision.mean(), ok.recall.mean(), ok.f1.mean(), ok.iou.mean())


def evaluate_one(dataset, mesh_config, sample, query, seg_root: Path, logger, sam_cuda_idx: Optional[int]):
    uid = sample["model_id"]
    mesh_path = Path(sample["mesh_path"])
    start = time.time()
    try:
        gt_faces = dataset.get_ground_truth(uid, query)
        if not gt_faces:
            return None
        run_config = copy.deepcopy(mesh_config)
        run_output_dir = seg_root / sample["category"] / uid / safe_name(query)
        run_config.output = str(run_output_dir)
        mesh_result = segment_mesh(str(mesh_path), run_config, visualize=False, text_prompt=query)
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
            raise FileNotFoundError(f"missing {face2label_file}")
        with face2label_file.open("r", encoding="utf-8") as f:
            face2label = json.load(f)
        predicted_faces = {int(fid) for fid in face2label.keys()}
        precision, recall, f1, iou, n_pred, n_gt, eval_space = compute_metrics(
            predicted_faces, gt_faces, result_dir, mesh_path.stem
        )
        return {
            "model_id": uid,
            "category": sample["category"],
            "query_term": query,
            "result_dir": str(result_dir),
            "eval_space": eval_space,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": iou,
            "num_pred_faces": n_pred,
            "num_gt_faces": n_gt,
            "status": "SUCCESS",
            "time_seconds": round(time.time() - start, 2),
            "error": None,
        }
    except Exception as exc:
        logger.error("%s/%s failed: %s", uid, query, exc)
        logger.debug("traceback:\n%s", traceback.format_exc())
        return {
            "model_id": uid,
            "category": sample["category"],
            "query_term": query,
            "result_dir": None,
            "eval_space": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "iou": None,
            "num_pred_faces": None,
            "num_gt_faces": None,
            "status": "ERROR",
            "time_seconds": round(time.time() - start, 2),
            "error": str(exc),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--mesh-config", default=str(DEFAULT_MESH_CONFIG_PATH))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--max-models", type=int, default=None)
    parser.add_argument("--max-queries-per-model", type=int, default=None)
    parser.add_argument("--model-ids", nargs="*", default=None)
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--query-terms", nargs="*", default=None)
    parser.add_argument("--no-skip-existing", action="store_true")
    args = parser.parse_args()

    output_root = Path(args.output_root)
    batch_dir = output_root / "batch_eval_results"
    seg_root = output_root / "mesh_segmentation_output"
    output_root.mkdir(parents=True, exist_ok=True)
    batch_dir.mkdir(parents=True, exist_ok=True)
    seg_root.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(output_root / "batch_eval_log.txt", encoding="utf-8"), logging.StreamHandler()],
    )
    logger = logging.getLogger("partobjaverse_tiny")

    dataset = PartObjaverseTinyDataset(Path(args.dataset_dir))
    samples = dataset.samples
    if args.categories:
        allowed = set(args.categories)
        samples = [s for s in samples if s["category"] in allowed]
    if args.model_ids:
        allowed = set(args.model_ids)
        samples = [s for s in samples if s["model_id"] in allowed]
    if args.max_models:
        samples = samples[: args.max_models]

    mesh_config = OmegaConf.load(args.mesh_config)
    mesh_config.output = str(seg_root)
    sam_device = resolve_sam_device(mesh_config)
    sam_cuda_idx = None
    if torch.cuda.is_available() and isinstance(sam_device, str) and sam_device.startswith("cuda:"):
        try:
            sam_cuda_idx = int(sam_device.split(":", 1)[1])
            torch.cuda.set_device(sam_cuda_idx)
        except Exception:
            sam_cuda_idx = None

    logger.info("PartObjaverse-Tiny evaluation")
    logger.info("dataset=%s samples=%d", args.dataset_dir, len(samples))
    logger.info("mesh_config=%s", args.mesh_config)
    logger.info("output_root=%s", output_root)

    results: List[Dict] = []
    checkpoint_file = batch_dir / "batch_eval_checkpoint.json"
    completed = set()
    if not args.no_skip_existing and checkpoint_file.exists():
        try:
            results = json.loads(checkpoint_file.read_text(encoding="utf-8")).get("results", [])
            completed = {(r["model_id"], r["query_term"]) for r in results}
            logger.info("loaded checkpoint with %d completed combinations", len(completed))
        except Exception as exc:
            logger.warning("failed to load checkpoint: %s", exc)

    allowed_queries = set(args.query_terms) if args.query_terms else None
    for sample in tqdm(samples, desc="models"):
        uid = sample["model_id"]
        queries = dataset.get_query_terms(uid)
        if allowed_queries is not None:
            queries = [q for q in queries if q in allowed_queries]
        if args.max_queries_per_model:
            queries = queries[: args.max_queries_per_model]
        logger.info("[%s] %s: %d queries", sample["category"], uid, len(queries))
        for query in tqdm(queries, desc=f"  {uid}", leave=False):
            if (uid, query) in completed:
                logger.info("skip completed %s/%s", uid, query)
                continue
            result = evaluate_one(dataset, mesh_config, sample, query, seg_root, logger, sam_cuda_idx)
            if result is not None:
                results.append(result)
                save_results(results, batch_dir, logger)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

    save_results(results, batch_dir, logger)


if __name__ == "__main__":
    main()