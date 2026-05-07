#!/usr/bin/env python3
"""
批量测试PartNet v0.3数据集中的样本

对每个样本测试多个查询词汇，并输出表格格式的结果。
支持断点续跑、错误处理、多种输出格式。
支持按复杂度级别筛选样本（simple/medium/complex/all）。
"""

import sys
import os
import resource
# 提高单进程可打开文件数上限，减轻 "Too many open files"（Linux 有效）
try:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = min(8192, hard) if hard != resource.RLIM_INFINITY else 8192
    if soft < target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
except Exception:
    pass

from pathlib import Path
import pandas as pd
import json
import copy
from tqdm import tqdm
from datetime import datetime
import time
import traceback
import logging
from typing import Dict, List, Optional
from omegaconf import OmegaConf
import gc
import multiprocessing as _mp

# 必须在 import torch 之前设置：fork 后再用 CUDA，子进程/退出阶段易出现 semaphore 警告或 segfault
try:
    _mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

import torch

# 路径设置
DEFAULT_PARTNET_DIR = Path("/home/pjh/dataset/PartNet/test_dataset_v0.3")
DEFAULT_SHAPENET_DIR = Path.home() / "dataset" / "SHAPENET_MESHES_TEST"
SAMESH_DIR = Path("/home/pjh/samesh")
DEFAULT_CONFIG_PATH = SAMESH_DIR / "configs/mesh_segmentation.yaml"
SHAPENET_CONFIG_PATH = SAMESH_DIR / "configs/mesh_shapenet_segmentation.yaml"
PARTOBJAVERSE_TINY_CONFIG_PATH = SAMESH_DIR / "configs/mesh_partnet_segmentation.yaml"
BATCH_CONFIG_PATH = SAMESH_DIR / "scripts/batch_eval_config.yaml"
OUTPUTS_ROOT = SAMESH_DIR / "outputs"
SCRIPT_DIR = SAMESH_DIR / "scripts"


def resolve_dataset_dir() -> Path:
    """解析实际使用的数据集目录，优先支持 ShapeNet 测试集。"""
    env_dataset_dir = os.environ.get("SAMESH_DATASET_DIR")
    if env_dataset_dir:
        return Path(env_dataset_dir).expanduser()

    if DEFAULT_SHAPENET_DIR.exists():
        return DEFAULT_SHAPENET_DIR

    return DEFAULT_PARTNET_DIR


DATASET_DIR = resolve_dataset_dir()


def is_shapenet_dataset(dataset_dir: Path) -> bool:
    """根据目录特征判断当前是否为 ShapeNet 测试集。"""
    return (
        (dataset_dir / "labeled_meshes_label_to_partname_simple.json").exists()
        and (dataset_dir / "split.txt").exists()
        and not (dataset_dir / "dataset_api.py").exists()
    )


def is_partobjaverse_tiny_dataset(dataset_dir: Path) -> bool:
    """根据目录特征判断当前是否为 PartObjaverse-Tiny 数据集。"""
    return (
        (dataset_dir / "PartObjaverse-Tiny_semantic.json").exists()
        and (dataset_dir / "PartObjaverse-Tiny_mesh").exists()
        and (dataset_dir / "PartObjaverse-Tiny_semantic_gt").exists()
    )


def get_output_paths(dataset_dir: Path) -> tuple[Path, Path]:
    """返回当前数据集的汇总结果目录和分割输出目录。"""
    if is_partobjaverse_tiny_dataset(dataset_dir):
        dataset_name = "partobjaverse_tiny"
    else:
        dataset_name = "shapenet" if is_shapenet_dataset(dataset_dir) else "partnet"
    dataset_output_root = OUTPUTS_ROOT / dataset_name
    return dataset_output_root / "batch_eval_results", dataset_output_root / "mesh_segmentation_output"


def get_config_path(dataset_dir: Path) -> Path:
    """按数据集选择分割配置。"""
    if is_partobjaverse_tiny_dataset(dataset_dir):
        return PARTOBJAVERSE_TINY_CONFIG_PATH
    if is_shapenet_dataset(dataset_dir):
        return SHAPENET_CONFIG_PATH
    return DEFAULT_CONFIG_PATH


BATCH_OUTPUT_DIR, SEGMENTATION_OUTPUT_DIR = get_output_paths(DATASET_DIR)
CONFIG_PATH = get_config_path(DATASET_DIR)

# 添加路径到sys.path
sys.path.insert(0, str(DATASET_DIR))
sys.path.insert(0, str(SAMESH_DIR / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

from samesh.models.sam_mesh import resolve_sam_device, segment_mesh
if is_partobjaverse_tiny_dataset(DATASET_DIR):
    import numpy as np

    class OpenVocabularyDataset:
        """PartObjaverse-Tiny adapter for batch_eval_simple.py."""

        def __init__(self, dataset_dir: str):
            self.dataset_dir = Path(dataset_dir)
            self.mesh_dir = self.dataset_dir / "PartObjaverse-Tiny_mesh"
            self.gt_dir = self.dataset_dir / "PartObjaverse-Tiny_semantic_gt"
            self.semantic_json = self.dataset_dir / "PartObjaverse-Tiny_semantic.json"
            with self.semantic_json.open("r", encoding="utf-8") as f:
                raw = json.load(f)

            samples = []
            self.uid_to_labels = {}
            self.uid_to_category = {}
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
                    samples.append({
                        "model_id": uid,
                        "category": str(category),
                        "mesh_path": str(mesh_path),
                        "model_dir": "PartObjaverse-Tiny_mesh",
                        "mesh_file": f"{uid}.glb",
                        "complexity_level": "all",
                    })
            samples.sort(key=lambda x: (x["category"], x["model_id"]))
            self.dataset_info = {"samples": samples}
            self._gt_cache = {}

        def get_mesh_path(self, model_id: str):
            return self.mesh_dir / f"{model_id}.glb"

        def get_tag_vocabulary(self, model_id: str) -> List[str]:
            return self.uid_to_labels.get(model_id, [])

        def get_all_vocabulary(self, model_id: str) -> List[str]:
            return self.get_tag_vocabulary(model_id)

        def get_ground_truth(self, model_id: str, query_term: str):
            labels = self.uid_to_labels.get(model_id, [])
            if query_term not in labels:
                return set()
            label_idx = labels.index(query_term)
            if model_id not in self._gt_cache:
                self._gt_cache[model_id] = np.load(self.gt_dir / f"{model_id}.npy")
            arr = self._gt_cache[model_id]
            return {int(i) for i in np.flatnonzero(arr == label_idx)}

    class OpenVocabularyEvaluator:
        def __init__(self, dataset_dir: str):
            self.dataset_dir = Path(dataset_dir)
elif (DATASET_DIR / "dataset_api.py").exists():
    from dataset_api import OpenVocabularyDataset
    from evaluate_openvocab import OpenVocabularyEvaluator
else:
    from shapenet_openvocab_api import OpenVocabularyDataset
    from shapenet_openvocab_api import OpenVocabularyEvaluator


def safe_query_name(query_term: str) -> str:
    """将查询词转换为安全目录名，避免路径分隔符等字符导致覆盖/写入失败。"""
    name = (query_term or "").strip().lower().replace(" ", "_")
    for ch in ["/", "\\", ":", "*", "?", "\"", "<", ">", "|"]:
        name = name.replace(ch, "_")
    return name or "empty_query"


def get_samples(dataset: OpenVocabularyDataset, complexity_filter: Optional[str] = None) -> List[Dict]:
    """
    获取数据集样本
    
    Args:
        dataset: 数据集对象
        complexity_filter: 复杂度筛选器，可选值：
            - None 或 'all': 返回所有样本
            - 'simple': 只返回 simple 复杂度的样本
            - 'medium': 只返回 medium 复杂度的样本
            - 'complex': 只返回 complex 复杂度的样本
            - 列表: 返回指定复杂度级别的样本，如 ['simple', 'medium']
    
    Returns:
        样本列表
    """
    samples = dataset.dataset_info.get("samples", [])
    
    if complexity_filter is None or complexity_filter == 'all':
        return samples
    
    if isinstance(complexity_filter, str):
        complexity_filter = [complexity_filter]
    
    if isinstance(complexity_filter, list):
        filtered_samples = [
            s for s in samples 
            if s.get("complexity_level") in complexity_filter
        ]
        return filtered_samples
    
    return samples


def get_query_terms(dataset: OpenVocabularyDataset, model_id: str, 
                   use_tag_vocab_only: bool = True) -> List[str]:
    """获取查询词汇列表"""
    if use_tag_vocab_only:
        return dataset.get_tag_vocabulary(model_id)
    else:
        return dataset.get_all_vocabulary(model_id)


def get_mesh_path(dataset: OpenVocabularyDataset, sample: Dict) -> Path:
    """根据样本元数据或数据集适配器解析 mesh 路径。"""
    if hasattr(dataset, "get_mesh_path"):
        mesh_path = dataset.get_mesh_path(sample["model_id"])
        if mesh_path is not None:
            return Path(mesh_path)

    model_dir_rel = sample["model_dir"]
    mesh_file = sample.get("mesh_file", "mesh.obj")
    return DATASET_DIR / model_dir_rel / mesh_file


def evaluate_single_combination(
    dataset: OpenVocabularyDataset,
    evaluator: OpenVocabularyEvaluator,
    config: OmegaConf,
    model_id: str,
    query_term: str,
    mesh_path: Path,
    output_dir: Path,
    logger: logging.Logger,
    sam_cuda_idx: Optional[int] = None,
) -> Optional[Dict]:
    """
    评估单个(model_id, query_term)组合
    
    返回结果字典，如果失败则返回None（不抛出异常）
    """
    try:
        start_time = time.time()
        
        # 1. 检查GT是否存在（原始面空间）
        gt_faces_original = dataset.get_ground_truth(model_id, query_term)
        if not gt_faces_original:
            logger.warning(f"  ⚠️  跳过 {model_id}/{query_term}: 无GT数据")
            return None
        
        # 2. 运行分割（使用 model_id/query_term 作为子目录，保留每个部件的独立结果）
        run_config = copy.deepcopy(config)
        query_dirname = safe_query_name(query_term)
        run_output_dir = Path(config.output) / model_id / query_dirname
        run_config.output = str(run_output_dir)
        mesh_result = segment_mesh(
            str(mesh_path),
            run_config,
            visualize=False,  # 批量测试关闭可视化加速
            text_prompt=query_term
        )
        
        # 立即清理 mesh_result 以释放资源
        del mesh_result
        gc.collect()
        if torch.cuda.is_available():
            if sam_cuda_idx is not None:
                with torch.cuda.device(sam_cuda_idx):
                    torch.cuda.empty_cache()
            else:
                torch.cuda.empty_cache()
        
        # 3. 加载 face2label.json（路径需与 segment_mesh 内部一致：output / filename.stem / *_face2label.json）
        result_dir = run_output_dir / mesh_path.stem
        face2label_file = result_dir / f"{mesh_path.stem}_face2label.json"
        
        if not face2label_file.exists():
            logger.error(f"  ❌ {model_id}/{query_term}: 未找到face2label.json")
            return None
        
        with open(face2label_file, "r") as f:
            face2label = json.load(f)

        # 预测面来自 segment_mesh 输出，若启用细分则为“细分后面空间”
        predicted_faces = set(int(fid) for fid in face2label.keys())
        parent_map_file = result_dir / f"{mesh_path.stem}_subdivision_parent_face_map.json"
        eval_space = "original_mesh"
        gt_faces_eval = set(int(fid) for fid in gt_faces_original)
        if parent_map_file.exists():
            try:
                with open(parent_map_file, "r", encoding="utf-8") as f:
                    parent_map = json.load(f)
                # 统一到“细分后面空间”评估：
                # - predicted_faces 已在细分后空间
                # - gt_faces_original 通过 parent_map(细分后face -> 原始face)反向映射到细分后空间
                n_sub_faces = len(parent_map)
                predicted_faces = {fid for fid in predicted_faces if 0 <= fid < n_sub_faces}
                gt_faces_original_set = set(int(fid) for fid in gt_faces_original)
                gt_faces_eval = {
                    sub_fid
                    for sub_fid, orig_fid in enumerate(parent_map)
                    if int(orig_fid) in gt_faces_original_set
                }
                eval_space = "subdivided_mesh"
            except Exception as remap_err:
                logger.warning(
                    f"  ⚠️  {model_id}/{query_term}: face映射文件读取失败，回退原始面空间评估 - {remap_err}"
                )
                gt_faces_eval = set(int(fid) for fid in gt_faces_original)
        
        # 4. 评估
        # 注意：不再调用 evaluator.evaluate_single（该接口固定在原始面空间对齐 GT）
        # 这里改为在当前 eval_space 下直接计算指标。
        intersection = predicted_faces & gt_faces_eval
        union = predicted_faces | gt_faces_eval
        precision = len(intersection) / len(predicted_faces) if predicted_faces else 0.0
        recall = len(intersection) / len(gt_faces_eval) if gt_faces_eval else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        iou = len(intersection) / len(union) if union else 0.0
        metrics = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": iou,
        }
        
        elapsed_time = time.time() - start_time
        
        # 5. 返回结果
        return {
            "model_id": model_id,
            "query_term": query_term,
            "result_dir": str(result_dir),
            "face2label_file": str(face2label_file),
            "eval_space": eval_space,
            "precision": metrics.get("precision", 0.0),
            "recall": metrics.get("recall", 0.0),
            "f1": metrics.get("f1", 0.0),
            "iou": metrics.get("iou", 0.0),
            "num_pred_faces": len(predicted_faces),
            "num_gt_faces": len(gt_faces_eval),
            "num_gt_faces_original": len(gt_faces_original),
            "status": "SUCCESS",
            "time_seconds": round(elapsed_time, 2),
            "error": None
        }
        
    except Exception as e:
        # 捕获所有异常，记录但不中断程序
        error_msg = str(e)
        error_trace = traceback.format_exc()
        logger.error(f"  ❌ {model_id}/{query_term}: 错误 - {error_msg}")
        logger.debug(f"  详细错误:\n{error_trace}")
        
        return {
            "model_id": model_id,
            "query_term": query_term,
            "result_dir": None,
            "face2label_file": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "iou": None,
            "num_pred_faces": None,
            "num_gt_faces": None,
            "status": "ERROR",
            "time_seconds": None,
            "error": error_msg
        }


def save_results(results: List[Dict], output_dir: Path, logger: logging.Logger):
    """保存结果到CSV、Markdown、JSON"""
    
    if not results:
        logger.warning("没有结果可保存")
        return
    
    df = pd.DataFrame(results)
    
    # CSV格式
    csv_file = output_dir / "batch_eval_results.csv"
    df.to_csv(csv_file, index=False, encoding='utf-8-sig')
    logger.info(f"✅ 保存CSV: {csv_file}")
    
    # JSON格式
    json_file = output_dir / "batch_eval_results.json"
    with open(json_file, "w", encoding='utf-8') as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "total_results": len(results),
            "results": results
        }, f, indent=2, ensure_ascii=False)
    logger.info(f"✅ 保存JSON: {json_file}")
    
    # Markdown格式
    md_file = output_dir / "batch_eval_results.md"
    with open(md_file, "w", encoding='utf-8') as f:
        f.write("# 批量评估结果\n\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("| 模型ID | 查询词汇 | Precision | Recall | F1 | IoU | 预测面数 | GT面数 | 状态 | 耗时(秒) |\n")
        f.write("|--------|---------|-----------|--------|----|----|---------|--------|------|---------|\n")
        
        for r in results:
            status_icon = "✅" if r["status"] == "SUCCESS" else "❌"
            precision_str = f"{r['precision']:.4f}" if r['precision'] is not None else 'N/A'
            recall_str = f"{r['recall']:.4f}" if r['recall'] is not None else 'N/A'
            f1_str = f"{r['f1']:.4f}" if r['f1'] is not None else 'N/A'
            iou_str = f"{r['iou']:.4f}" if r['iou'] is not None else 'N/A'
            pred_faces_str = str(r['num_pred_faces']) if r['num_pred_faces'] is not None else 'N/A'
            gt_faces_str = str(r['num_gt_faces']) if r['num_gt_faces'] is not None else 'N/A'
            time_str = str(r['time_seconds']) if r['time_seconds'] is not None else 'N/A'
            
            f.write(f"| {r['model_id']} | {r['query_term']} | "
                   f"{precision_str} | {recall_str} | {f1_str} | {iou_str} | "
                   f"{pred_faces_str} | {gt_faces_str} | "
                   f"{status_icon} | {time_str} |\n")
    
    logger.info(f"✅ 保存Markdown: {md_file}")
    
    # 保存检查点
    checkpoint_file = output_dir / "batch_eval_checkpoint.json"
    with open(checkpoint_file, "w", encoding='utf-8') as f:
        json.dump({"results": results}, f, indent=2, ensure_ascii=False)


def print_statistics(results: List[Dict], logger: logging.Logger):
    """输出统计信息"""
    if not results:
        logger.warning("没有结果可统计")
        return
    
    df = pd.DataFrame(results)
    success_df = df[df["status"] == "SUCCESS"]
    
    logger.info("\n" + "=" * 80)
    logger.info("评估统计")
    logger.info("=" * 80)
    logger.info(f"总测试数: {len(results)}")
    logger.info(f"成功数: {len(success_df)}")
    logger.info(f"失败数: {len(results) - len(success_df)}")
    logger.info(f"成功率: {len(success_df)/len(results)*100:.2f}%")
    
    if len(success_df) > 0:
        logger.info(f"\n平均指标 (仅成功案例):")
        logger.info(f"  Precision: {success_df['precision'].mean():.4f}")
        logger.info(f"  Recall: {success_df['recall'].mean():.4f}")
        logger.info(f"  F1: {success_df['f1'].mean():.4f}")
        logger.info(f"  IoU: {success_df['iou'].mean():.4f}")
        logger.info(f"  平均耗时: {success_df['time_seconds'].mean():.2f}秒")
        
        # 按模型ID统计（如果有复杂度信息）
        if 'model_id' in success_df.columns:
            unique_models = success_df['model_id'].nunique()
            logger.info(f"  评估的模型数: {unique_models}")
    
    logger.info("=" * 80)


def batch_evaluate(batch_config: OmegaConf):
    """批量评估主函数"""
    
    # 1. 初始化
    BATCH_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # 设置日志
    log_file = BATCH_OUTPUT_DIR / "batch_eval_log.txt"
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 80)
    logger.info("批量评估开始")
    logger.info(f"数据集目录: {DATASET_DIR}")
    logger.info(f"汇总结果目录(基目录): {BATCH_OUTPUT_DIR}")
    logger.info(f"分割输出目录(基目录): {SEGMENTATION_OUTPUT_DIR}")
    complexity_filter = batch_config.get('complexity_filter', 'all')
    logger.info(f"配置: use_tag_vocab_only={batch_config.use_tag_vocab_only}, "
                f"start_model_index={batch_config.get('start_model_index', 0)}, "
                f"max_models={batch_config.get('max_models')}, "
                f"max_queries_per_model={batch_config.max_queries_per_model}, "
                f"complexity_filter={complexity_filter}")
    logger.info("=" * 80)
    
    # 2. 加载数据集和配置
    dataset = OpenVocabularyDataset(str(DATASET_DIR))
    evaluator = OpenVocabularyEvaluator(str(DATASET_DIR))
    mesh_config = OmegaConf.load(str(CONFIG_PATH))
    mesh_config.output = str(SEGMENTATION_OUTPUT_DIR)

    # 与 SAM 使用同一张卡作为 PyTorch 当前设备；否则 empty_cache/synchronize 默认作用在 cuda:0，
    # 在 0 号卡被占满时会误报 OOM，即使自动选卡已选到空闲 GPU。
    _sam_dev_str = resolve_sam_device(mesh_config)
    _sam_cuda_idx: Optional[int] = None
    if torch.cuda.is_available() and isinstance(_sam_dev_str, str) and _sam_dev_str.startswith("cuda:"):
        try:
            _sam_cuda_idx = int(_sam_dev_str.split(":", 1)[1])
        except ValueError:
            _sam_cuda_idx = None
        else:
            torch.cuda.set_device(_sam_cuda_idx)
            logger.info(f"PyTorch 当前 CUDA 设备已与 SAM 对齐: {_sam_dev_str}")

    # 3. 获取样本（根据复杂度筛选），支持分段测试
    all_samples = get_samples(dataset, complexity_filter)
    start_idx = batch_config.get('start_model_index', 0)
    all_samples = all_samples[start_idx:]

    # 额外：按 category 限制每个类最多取 N 个模型
    # 以满足“每类最多跑 50 个模型（不足则全跑）”
    max_models_per_category = batch_config.get('max_models_per_category', None)
    if max_models_per_category is not None:
        max_models_per_category = int(max_models_per_category)
        if max_models_per_category > 0:
            selected_samples = []
            category_counts = {}
            for s in all_samples:
                cat = s.get("category", "unknown")
                cur = category_counts.get(cat, 0)
                if cur < max_models_per_category:
                    selected_samples.append(s)
                    category_counts[cat] = cur + 1
            all_samples = selected_samples
            logger.info(
                f"按 category 截断：每类最多 {max_models_per_category} 个模型；"
                f"最终本段样本数={len(all_samples)}，类别数={len(category_counts)}"
            )

    # 可选：再做全局 max_models 截断
    # 注意：当已启用 max_models_per_category 时，为了满足“每类最多 N 个模型”的目标，
    # 这里不再使用 max_models 继续截断，避免总量限制导致某些类跑不到 N。
    if batch_config.get('max_models') and max_models_per_category is None:
        all_samples = all_samples[:batch_config.max_models]
    
    logger.info(f"本段测试: 从全量第 {start_idx} 个样本起，共 {len(all_samples)} 个模型（分段可避免 Too many open files）")
    
    # 统计各复杂度级别的样本数
    complexity_counts = {}
    for sample in all_samples:
        complexity = sample.get("complexity_level", "unknown")
        complexity_counts[complexity] = complexity_counts.get(complexity, 0) + 1
    
    logger.info(f"找到 {len(all_samples)} 个样本")
    for complexity, count in sorted(complexity_counts.items()):
        logger.info(f"  - {complexity}: {count} 个样本")
    
    # 5. 批量评估（按 category 分目录输出）
    #    这样可以避免不同类别的结果混在一起，且每个类别各自维护 checkpoint。
    from collections import defaultdict
    samples_by_category = defaultdict(list)
    for s in all_samples:
        samples_by_category[s.get("category", "unknown")].append(s)

    _cats_env = (os.environ.get("SAMESH_BATCH_CATEGORIES") or "").strip()
    _cats_cfg = batch_config.get("categories_only", None)
    if _cats_env:
        _allow = {c.strip() for c in _cats_env.split(",") if c.strip()}
    elif _cats_cfg is not None:
        if isinstance(_cats_cfg, str):
            _allow = {_cats_cfg.strip()} if _cats_cfg.strip() else set()
        else:
            _allow = {str(c).strip() for c in _cats_cfg if str(c).strip()}
    else:
        _allow = None
    if _allow is not None and _allow:
        _before = len(samples_by_category)
        samples_by_category = {
            k: v for k, v in samples_by_category.items() if k in _allow
        }
        logger.info(
            f"类别过滤 categories_only / SAMESH_BATCH_CATEGORIES={sorted(_allow)}："
            f"保留 {len(samples_by_category)}/{_before} 个类"
        )

    BASE_BATCH_OUTPUT_DIR = BATCH_OUTPUT_DIR
    BASE_SEGMENTATION_OUTPUT_DIR = SEGMENTATION_OUTPUT_DIR

    for cat, cat_samples in sorted(samples_by_category.items(), key=lambda x: x[0]):
        if not cat_samples:
            continue

        cat_batch_output_dir = BASE_BATCH_OUTPUT_DIR / cat
        cat_segmentation_output_dir = BASE_SEGMENTATION_OUTPUT_DIR / cat
        cat_batch_output_dir.mkdir(parents=True, exist_ok=True)
        cat_segmentation_output_dir.mkdir(parents=True, exist_ok=True)

        # 每个类别独立 checkpoint
        checkpoint_file = cat_batch_output_dir / "batch_eval_checkpoint.json"
        completed_combinations = set()
        results = []

        if batch_config.skip_existing and checkpoint_file.exists():
            try:
                with open(checkpoint_file, "r", encoding='utf-8') as f:
                    checkpoint = json.load(f)
                    results = checkpoint.get("results", [])
                    completed_combinations = set(
                        (item["model_id"], item["query_term"])
                        for item in results
                    )
                logger.info(f"[{cat}] 加载检查点: {len(completed_combinations)} 个已完成组合")
            except Exception as e:
                logger.warning(f"[{cat}] 加载检查点失败: {e}，将从头开始")
                results = []
                completed_combinations = set()

        # 更新分割输出根目录（按类别）
        mesh_config.output = str(cat_segmentation_output_dir)

        total_combinations = 0
        for sample in tqdm(cat_samples, desc=f"[{cat}] 处理模型"):
            model_id = sample["model_id"]
            mesh_path = get_mesh_path(dataset, sample)

            if not mesh_path.exists():
                logger.warning(f"[{cat}] ⚠️  跳过 {model_id}: mesh文件不存在 - {mesh_path}")
                continue

            # 获取查询词汇
            query_terms = get_query_terms(dataset, model_id, batch_config.use_tag_vocab_only)
            if batch_config.max_queries_per_model:
                query_terms = query_terms[:batch_config.max_queries_per_model]

            logger.info(f"\n[{cat}] 处理模型 {model_id} ({len(query_terms)} 个查询词)")

            for query_term in tqdm(query_terms, desc=f"  {model_id}", leave=False):
                total_combinations += 1

                # 检查是否已完成
                if (model_id, query_term) in completed_combinations:
                    logger.info(f"[{cat}]   ⏭️  跳过 {model_id}/{query_term}: 已完成")
                    continue

                # 评估
                result = evaluate_single_combination(
                    dataset, evaluator, mesh_config,
                    model_id, query_term, mesh_path, cat_batch_output_dir, logger,
                    sam_cuda_idx=_sam_cuda_idx,
                )

                if result:
                    results.append(result)

                    # 定期保存检查点
                    if len(results) % 10 == 0:
                        save_results(results, cat_batch_output_dir, logger)

                # 清理资源，防止文件句柄泄漏
                gc.collect()
                gc.collect()  # 两次调用以确保清理循环引用
                if torch.cuda.is_available() and _sam_cuda_idx is not None:
                    with torch.cuda.device(_sam_cuda_idx):
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                elif torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()

        # 保存最终结果（每个类别一套）
        save_results(results, cat_batch_output_dir, logger)
        print_statistics(results, logger)


if __name__ == "__main__":
    # multiprocessing 已在 import torch 之前设为 spawn（见文件顶部）

    # 加载批量评估配置
    if not BATCH_CONFIG_PATH.exists():
        print(f"错误: 配置文件不存在: {BATCH_CONFIG_PATH}")
        print("请先创建配置文件 batch_eval_config.yaml")
        sys.exit(1)
    
    batch_config = OmegaConf.load(str(BATCH_CONFIG_PATH))
    batch_evaluate(batch_config)

