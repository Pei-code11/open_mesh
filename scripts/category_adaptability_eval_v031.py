#!/usr/bin/env python3
"""
PartNet v0.3.1 数据集 - SAMesh OpenMesh 类别适配性评估脚本

目的：
1. 评估改进后的 SAMesh OpenMesh 在24个类别上的性能
2. 找出最适合的数据种类
3. 生成指导意见，作为后续 plan 模式的前置

数据集：/home/pjh/dataset/PartNet/test_dataset_v0.3.1
- 240个样本，24个类别，每个类别10个样本
- 复杂度分布：simple 40%, medium 40%, complex 20%
"""

import sys
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from collections import defaultdict
from datetime import datetime
import pandas as pd
import numpy as np
from tqdm import tqdm
import logging
import traceback
import time

from omegaconf import OmegaConf

# 路径设置
DATASET_DIR = Path("/home/pjh/dataset/PartNet/test_dataset_v0.3.1")
SAMESH_DIR = Path("/home/pjh/samesh")
CONFIG_PATH = SAMESH_DIR / "configs/mesh_segmentation.yaml"
EVAL_CONFIG_PATH = SAMESH_DIR / "scripts/category_eval_config.yaml"
OUTPUT_DIR = SAMESH_DIR / "outputs/category_adaptability_eval"

# 添加路径
sys.path.insert(0, str(DATASET_DIR))
sys.path.insert(0, str(SAMESH_DIR / "src"))
sys.path.insert(0, str(SAMESH_DIR / "scripts"))

# 使用本地API（因为数据集目录文件权限问题）
from partnet_v031_api import PartNetV031Dataset
from samesh.models.sam_mesh import segment_mesh


def calculate_metrics(predicted: set, ground_truth: set) -> Dict:
    """计算评估指标"""
    if len(ground_truth) == 0:
        return {
            "precision": 1.0 if len(predicted) == 0 else 0.0,
            "recall": 1.0,
            "f1": 1.0 if len(predicted) == 0 else 0.0,
            "iou": 1.0 if len(predicted) == 0 else 0.0
        }
    
    intersection = len(predicted & ground_truth)
    precision = intersection / len(predicted) if len(predicted) > 0 else 0.0
    recall = intersection / len(ground_truth)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    iou = intersection / len(predicted | ground_truth) if len(predicted | ground_truth) > 0 else 0.0
    
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou
    }


class CategoryAdaptabilityEvaluator:
    """类别适配性评估器"""
    
    def __init__(self, dataset_dir: Path, config_path: Path, eval_config_path: Path):
        self.dataset = PartNetV031Dataset(str(dataset_dir))
        self.dataset_dir = dataset_dir
        self.config = OmegaConf.load(str(config_path))
        self.eval_config = OmegaConf.load(str(eval_config_path))
        
        # 加载数据集信息
        dataset_info_file = dataset_dir / "dataset_info.json"
        with open(dataset_info_file, 'r', encoding='utf-8') as f:
            self.dataset_info = json.load(f)
        
        # 设置输出目录
        self.output_dir = Path(self.eval_config.get("output_dir", OUTPUT_DIR))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 设置日志
        log_file = self.output_dir / "category_eval.log"
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def evaluate_single_query(
        self,
        model_id: str,
        query: str,
        mesh_path: Path,
        progress_info: Optional[Dict] = None
    ) -> Optional[Dict]:
        """评估单个查询"""
        try:
            # 输出当前测试词汇
            if progress_info:
                self.logger.info(
                    f"  [{progress_info.get('category_idx', '?')}/{progress_info.get('total_categories', '?')}] "
                    f"类别: {progress_info.get('category', '?')} | "
                    f"[{progress_info.get('sample_idx', '?')}/{progress_info.get('total_samples', '?')}] "
                    f"样本: {model_id} ({progress_info.get('complexity', '?')}) | "
                    f"[{progress_info.get('query_idx', '?')}/{progress_info.get('total_queries', '?')}] "
                    f"查询: '{query}'"
                )
            else:
                self.logger.info(f"  测试查询: '{query}' (模型: {model_id})")
            
            # 获取 ground truth
            gt_faces = set(self.dataset.resolve(model_id, query))
            if not gt_faces:
                self.logger.warning(f"    警告: 查询 '{query}' 无ground truth数据，跳过")
                return None
            
            # 运行 SAMesh 分割
            self.logger.info(f"    运行SAMesh分割...")
            mesh_result = segment_mesh(
                str(mesh_path),
                self.config,
                visualize=False,
                text_prompt=query
            )
            
            # 加载预测结果
            result_dir = Path(self.config.output) / mesh_path.stem
            face2label_file = result_dir / f"{mesh_path.stem}_face2label.json"
            
            if not face2label_file.exists():
                self.logger.warning(f"未找到预测结果: {face2label_file}")
                return None
            
            with open(face2label_file, "r") as f:
                face2label = json.load(f)
            
            # face2label格式: {face_id: label}
            # SAM3的label在后续处理中可能被重新映射，所以使用所有非零label的面作为预测结果
            # 通常SAM3只返回一个查询词的分割结果，所有非零label都对应查询词
            predicted_faces = set(int(fid) for fid, label in face2label.items() if label != 0)
            
            if len(predicted_faces) == 0:
                self.logger.warning(f"    警告: 预测结果为空，face2label中所有label都是0")
                return None
            
            # 使用本地 calculate_metrics 评估
            metrics = calculate_metrics(predicted_faces, gt_faces)
            
            # 输出评估结果
            self.logger.info(
                f"    ✅ 完成 | IoU: {metrics['iou']:.4f} | F1: {metrics['f1']:.4f} | "
                f"Precision: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f} | "
                f"预测面数: {len(predicted_faces)} | GT面数: {len(gt_faces)}"
            )
            
            return {
                "query": query,
                "metrics": metrics,
                "num_pred": len(predicted_faces),
                "num_gt": len(gt_faces),
                "status": "SUCCESS"
            }
            
        except Exception as e:
            self.logger.error(f"评估失败 {model_id}/{query}: {e}")
            self.logger.debug(traceback.format_exc())
            return {
                "query": query,
                "status": "ERROR",
                "error": str(e)
            }
    
    def evaluate_category(
        self,
        category: str,
        max_samples: Optional[int] = None,
        max_queries_per_sample: Optional[int] = None,
        category_idx: Optional[int] = None,
        total_categories: Optional[int] = None
    ) -> Dict:
        """评估单个类别的所有样本"""
        # 获取该类别的所有样本
        samples = [
            s for s in self.dataset_info["samples"]
            if s["category"] == category
        ]
        
        if max_samples:
            samples = samples[:max_samples]
        
        # 输出类别开始信息
        if category_idx is not None and total_categories is not None:
            self.logger.info(
                f"\n{'='*80}\n"
                f"类别进度: [{category_idx}/{total_categories}] {category}\n"
                f"样本数量: {len(samples)}\n"
                f"{'='*80}"
            )
        else:
            self.logger.info(f"\n评估类别: {category} ({len(samples)} 个样本)")
        
        category_results = {
            "category": category,
            "samples": [],
            "summary": {}
        }
        
        all_metrics = []
        total_samples = len(samples)
        
        for sample_idx, sample in enumerate(samples, 1):
            model_id = sample["model_id"]
            complexity = sample["complexity_level"]
            model_dir = self.dataset_dir / sample["model_dir"]
            mesh_path = model_dir / "mesh.obj"
            
            # 输出样本开始信息
            self.logger.info(
                f"\n  [{category_idx or '?'}/{total_categories or '?'}] "
                f"类别: {category} | "
                f"样本进度: [{sample_idx}/{total_samples}] {model_id} "
                f"(复杂度: {complexity})"
            )
            
            if not mesh_path.exists():
                self.logger.warning(f"    ⚠️  跳过: mesh文件不存在 - {mesh_path}")
                continue
            
            # 获取查询词汇
            vocab = self.dataset.get_all_vocabulary(model_id)
            if max_queries_per_sample:
                vocab = vocab[:max_queries_per_sample]
            
            total_queries = len(vocab)
            self.logger.info(f"    查询词汇数量: {total_queries}")
            
            sample_results = {
                "model_id": model_id,
                "complexity": complexity,
                "queries": []
            }
            
            for query_idx, query in enumerate(vocab, 1):
                # 准备进度信息
                progress_info = {
                    "category_idx": category_idx,
                    "total_categories": total_categories,
                    "category": category,
                    "sample_idx": sample_idx,
                    "total_samples": total_samples,
                    "query_idx": query_idx,
                    "total_queries": total_queries,
                    "complexity": complexity
                }
                
                result = self.evaluate_single_query(
                    model_id, query, mesh_path, progress_info=progress_info
                )
                if result:
                    sample_results["queries"].append(result)
                    if result["status"] == "SUCCESS":
                        all_metrics.append(result["metrics"])
            
            category_results["samples"].append(sample_results)
            
            # 输出样本完成信息
            sample_success = sum(1 for q in sample_results["queries"] if q.get("status") == "SUCCESS")
            self.logger.info(
                f"  ✅ 样本 {model_id} 完成: {sample_success}/{total_queries} 个查询成功"
            )
        
        # 计算类别汇总
        if all_metrics:
            category_results["summary"] = {
                "num_samples": len(category_results["samples"]),
                "num_queries": len(all_metrics),
                "mean_iou": float(np.mean([m["iou"] for m in all_metrics])),
                "std_iou": float(np.std([m["iou"] for m in all_metrics])),
                "mean_f1": float(np.mean([m["f1"] for m in all_metrics])),
                "mean_precision": float(np.mean([m["precision"] for m in all_metrics])),
                "mean_recall": float(np.mean([m["recall"] for m in all_metrics])),
            }
            
            # 输出类别汇总
            summary = category_results["summary"]
            self.logger.info(
                f"\n  📊 类别 {category} 汇总:\n"
                f"    样本数: {summary['num_samples']} | "
                f"查询数: {summary['num_queries']}\n"
                f"    Mean IoU: {summary['mean_iou']:.4f} (±{summary['std_iou']:.4f}) | "
                f"Mean F1: {summary['mean_f1']:.4f}\n"
                f"    Mean Precision: {summary['mean_precision']:.4f} | "
                f"Mean Recall: {summary['mean_recall']:.4f}"
            )
        else:
            self.logger.warning(f"  ⚠️  类别 {category} 无有效评估结果")
        
        return category_results
    
    def evaluate_all_categories(
        self,
        max_samples_per_category: Optional[int] = None,
        max_queries_per_sample: Optional[int] = None
    ) -> Dict:
        """评估所有24个类别"""
        categories = sorted(set(s["category"] for s in self.dataset_info["samples"]))
        
        self.logger.info(f"开始评估 {len(categories)} 个类别")
        if max_samples_per_category:
            self.logger.info(f"每个类别最多 {max_samples_per_category} 个样本")
        if max_queries_per_sample:
            self.logger.info(f"每个样本最多 {max_queries_per_sample} 个查询")
        
        all_results = {
            "timestamp": datetime.now().isoformat(),
            "config": {
                "max_samples_per_category": max_samples_per_category,
                "max_queries_per_sample": max_queries_per_sample
            },
            "categories": {}
        }
        
        # 加载检查点和已有结果
        checkpoint_file = self.output_dir / "checkpoint.json"
        results_file = self.output_dir / "category_evaluation_results.json"
        completed_categories = set()
        
        if self.eval_config.get("skip_existing", True) and checkpoint_file.exists():
            try:
                with open(checkpoint_file, "r", encoding='utf-8') as f:
                    checkpoint = json.load(f)
                    completed_categories = set(checkpoint.get("completed_categories", []))
                self.logger.info(f"加载检查点: {len(completed_categories)} 个已完成类别")
                
                # 加载已有的评估结果
                if results_file.exists():
                    with open(results_file, "r", encoding='utf-8') as f:
                        saved_results = json.load(f)
                        if "evaluation" in saved_results:
                            all_results["categories"] = saved_results["evaluation"].get("categories", {})
                            self.logger.info(f"加载已有结果: {len(all_results['categories'])} 个类别")
            except Exception as e:
                self.logger.warning(f"加载检查点/结果失败: {e}，将从头开始")
                completed_categories = set()
        
        total_categories = len(categories)
        completed_count = len(completed_categories)
        
        self.logger.info(
            f"\n{'='*80}\n"
            f"开始评估所有类别\n"
            f"总类别数: {total_categories}\n"
            f"已完成: {completed_count}\n"
            f"待评估: {total_categories - completed_count}\n"
            f"{'='*80}\n"
        )
        
        for category_idx, category in enumerate(categories, 1):
            if category in completed_categories:
                self.logger.info(f"⏭️  跳过已完成类别 [{category_idx}/{total_categories}]: {category}")
                continue
            
            # 计算实际类别索引（排除已完成的）
            actual_idx = category_idx - sum(1 for c in categories[:category_idx-1] if c in completed_categories)
            remaining = total_categories - completed_count - actual_idx + 1
            
            self.logger.info(
                f"\n{'#'*80}\n"
                f"开始评估类别 [{category_idx}/{total_categories}] {category}\n"
                f"剩余类别数: {remaining}\n"
                f"{'#'*80}"
            )
            
            result = self.evaluate_category(
                category,
                max_samples=max_samples_per_category,
                max_queries_per_sample=max_queries_per_sample,
                category_idx=category_idx,
                total_categories=total_categories
            )
            all_results["categories"][category] = result
            
            # 保存检查点
            completed_categories.add(category)
            completed_count += 1
            with open(checkpoint_file, "w", encoding='utf-8') as f:
                json.dump({"completed_categories": list(completed_categories)}, f, indent=2)
            
            # 输出总体进度
            self.logger.info(
                f"\n{'='*80}\n"
                f"✅ 类别 {category} 评估完成\n"
                f"总体进度: {completed_count}/{total_categories} ({completed_count/total_categories*100:.1f}%)\n"
                f"剩余类别: {total_categories - completed_count}\n"
                f"{'='*80}\n"
            )
        
        return all_results
    
    def generate_recommendations(self, all_results: Dict) -> Dict:
        """生成类别推荐和指导意见"""
        categories = all_results["categories"]
        
        # 计算每个类别的得分（基于 IoU）
        category_scores = []
        for cat_name, cat_data in categories.items():
            summary = cat_data.get("summary", {})
            if summary and summary.get("num_queries", 0) > 0:
                category_scores.append({
                    "category": cat_name,
                    "mean_iou": summary.get("mean_iou", 0.0),
                    "std_iou": summary.get("std_iou", 0.0),
                    "mean_f1": summary.get("mean_f1", 0.0),
                    "mean_precision": summary.get("mean_precision", 0.0),
                    "mean_recall": summary.get("mean_recall", 0.0),
                    "num_samples": summary.get("num_samples", 0),
                    "num_queries": summary.get("num_queries", 0)
                })
        
        # 按 IoU 排序
        category_scores.sort(key=lambda x: x["mean_iou"], reverse=True)
        
        # 分类推荐
        recommendations = {
            "highly_recommended": [],  # IoU > 0.7
            "recommended": [],         # 0.5 < IoU <= 0.7
            "moderate": [],           # 0.3 < IoU <= 0.5
            "not_recommended": []     # IoU <= 0.3
        }
        
        for score in category_scores:
            iou = score["mean_iou"]
            if iou > 0.7:
                recommendations["highly_recommended"].append(score)
            elif iou > 0.5:
                recommendations["recommended"].append(score)
            elif iou > 0.3:
                recommendations["moderate"].append(score)
            else:
                recommendations["not_recommended"].append(score)
        
        return {
            "category_rankings": category_scores,
            "recommendations": recommendations,
            "summary": {
                "total_categories": len(category_scores),
                "highly_recommended": len(recommendations["highly_recommended"]),
                "recommended": len(recommendations["recommended"]),
                "moderate": len(recommendations["moderate"]),
                "not_recommended": len(recommendations["not_recommended"])
            }
        }
    
    def save_results(self, all_results: Dict, recommendations: Dict):
        """保存结果"""
        # JSON 格式
        json_file = self.output_dir / "category_evaluation_results.json"
        with open(json_file, "w", encoding='utf-8') as f:
            json.dump({
                "evaluation": all_results,
                "recommendations": recommendations
            }, f, indent=2, ensure_ascii=False)
        self.logger.info(f"✅ 保存完整结果: {json_file}")
        
        # CSV 格式（类别汇总）
        category_summary = []
        for cat_name, cat_data in all_results["categories"].items():
            summary = cat_data.get("summary", {})
            if summary:
                category_summary.append({
                    "category": cat_name,
                    "num_samples": summary.get("num_samples", 0),
                    "num_queries": summary.get("num_queries", 0),
                    "mean_iou": summary.get("mean_iou", 0.0),
                    "std_iou": summary.get("std_iou", 0.0),
                    "mean_f1": summary.get("mean_f1", 0.0),
                    "mean_precision": summary.get("mean_precision", 0.0),
                    "mean_recall": summary.get("mean_recall", 0.0)
                })
        
        df = pd.DataFrame(category_summary)
        csv_file = self.output_dir / "category_summary.csv"
        df.to_csv(csv_file, index=False, encoding='utf-8-sig')
        self.logger.info(f"✅ 保存类别汇总: {csv_file}")
        
        # Markdown 报告
        md_file = self.output_dir / "category_recommendations.md"
        self.generate_markdown_report(recommendations, md_file)
        self.logger.info(f"✅ 保存Markdown报告: {md_file}")
    
    def generate_markdown_report(self, recommendations: Dict, output_file: Path):
        """生成Markdown格式的推荐报告"""
        # 安全获取推荐分类
        recs = recommendations.get("recommendations", {})
        highly_recommended = recs.get("highly_recommended", [])
        recommended = recs.get("recommended", [])
        moderate = recs.get("moderate", [])
        not_recommended = recs.get("not_recommended", [])
        category_rankings = recommendations.get("category_rankings", [])
        
        with open(output_file, "w", encoding='utf-8') as f:
            f.write("# SAMesh OpenMesh 类别适配性评估报告\n\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # 摘要
            summary = recommendations.get("summary", {})
            f.write("## 评估摘要\n\n")
            f.write(f"- **总类别数**: {summary.get('total_categories', 0)}\n")
            f.write(f"- **强烈推荐** (IoU > 0.7): {summary.get('highly_recommended', 0)}\n")
            f.write(f"- **推荐** (0.5 < IoU ≤ 0.7): {summary.get('recommended', 0)}\n")
            f.write(f"- **中等** (0.3 < IoU ≤ 0.5): {summary.get('moderate', 0)}\n")
            f.write(f"- **不推荐** (IoU ≤ 0.3): {summary.get('not_recommended', 0)}\n\n")
            
            # 强烈推荐
            f.write("## 强烈推荐类别 (IoU > 0.7)\n\n")
            f.write("这些类别最适合改进后的 SAMesh OpenMesh，建议优先使用。\n\n")
            f.write("| 类别 | Mean IoU | Std IoU | Mean F1 | Mean Precision | Mean Recall | 样本数 | 查询数 |\n")
            f.write("|------|----------|---------|---------|----------------|------------|--------|--------|\n")
            for cat in highly_recommended:
                f.write(f"| {cat['category']} | {cat['mean_iou']:.4f} | "
                       f"{cat['std_iou']:.4f} | {cat['mean_f1']:.4f} | "
                       f"{cat['mean_precision']:.4f} | {cat['mean_recall']:.4f} | "
                       f"{cat['num_samples']} | {cat['num_queries']} |\n")
            if not highly_recommended:
                f.write("| (无) | - | - | - | - | - | - | - |\n")
            f.write("\n")
            
            # 推荐类别
            f.write("## 推荐类别 (0.5 < IoU ≤ 0.7)\n\n")
            f.write("这些类别表现良好，适合使用。\n\n")
            f.write("| 类别 | Mean IoU | Std IoU | Mean F1 | Mean Precision | Mean Recall | 样本数 | 查询数 |\n")
            f.write("|------|----------|---------|---------|----------------|------------|--------|--------|\n")
            for cat in recommended:
                f.write(f"| {cat['category']} | {cat['mean_iou']:.4f} | "
                       f"{cat['std_iou']:.4f} | {cat['mean_f1']:.4f} | "
                       f"{cat['mean_precision']:.4f} | {cat['mean_recall']:.4f} | "
                       f"{cat['num_samples']} | {cat['num_queries']} |\n")
            if not recommended:
                f.write("| (无) | - | - | - | - | - | - | - |\n")
            f.write("\n")
            
            # 中等类别
            f.write("## 中等类别 (0.3 < IoU ≤ 0.5)\n\n")
            f.write("这些类别表现一般，可能需要进一步优化。\n\n")
            f.write("| 类别 | Mean IoU | Std IoU | Mean F1 | Mean Precision | Mean Recall | 样本数 | 查询数 |\n")
            f.write("|------|----------|---------|---------|----------------|------------|--------|--------|\n")
            for cat in moderate:
                f.write(f"| {cat['category']} | {cat['mean_iou']:.4f} | "
                       f"{cat['std_iou']:.4f} | {cat['mean_f1']:.4f} | "
                       f"{cat['mean_precision']:.4f} | {cat['mean_recall']:.4f} | "
                       f"{cat['num_samples']} | {cat['num_queries']} |\n")
            if not moderate:
                f.write("| (无) | - | - | - | - | - | - | - |\n")
            f.write("\n")
            
            # 不推荐类别
            f.write("## 不推荐类别 (IoU ≤ 0.3)\n\n")
            f.write("这些类别表现较差，不建议优先使用。\n\n")
            f.write("| 类别 | Mean IoU | Std IoU | Mean F1 | Mean Precision | Mean Recall | 样本数 | 查询数 |\n")
            f.write("|------|----------|---------|---------|----------------|------------|--------|--------|\n")
            for cat in not_recommended:
                f.write(f"| {cat['category']} | {cat['mean_iou']:.4f} | "
                       f"{cat['std_iou']:.4f} | {cat['mean_f1']:.4f} | "
                       f"{cat['mean_precision']:.4f} | {cat['mean_recall']:.4f} | "
                       f"{cat['num_samples']} | {cat['num_queries']} |\n")
            if not not_recommended:
                f.write("| (无) | - | - | - | - | - | - | - |\n")
            f.write("\n")
            
            # 完整排名
            f.write("## 完整类别排名\n\n")
            f.write("按 Mean IoU 降序排列：\n\n")
            f.write("| 排名 | 类别 | Mean IoU | Std IoU | Mean F1 | Mean Precision | Mean Recall |\n")
            f.write("|------|------|----------|---------|---------|----------------|------------|\n")
            for idx, cat in enumerate(category_rankings, 1):
                f.write(f"| {idx} | {cat['category']} | {cat['mean_iou']:.4f} | "
                       f"{cat['std_iou']:.4f} | {cat['mean_f1']:.4f} | "
                       f"{cat['mean_precision']:.4f} | {cat['mean_recall']:.4f} |\n")
            if not category_rankings:
                f.write("| (无数据) | - | - | - | - | - | - |\n")
            f.write("\n")
            
            # 指导意见
            f.write("## 指导意见\n\n")
            f.write("### 1. 优先使用类别\n")
            f.write("建议优先使用 **强烈推荐** 和 **推荐** 类别的数据，这些类别在改进后的 SAMesh OpenMesh 上表现最佳。\n\n")
            
            f.write("### 2. 优化方向\n")
            f.write("对于 **中等** 和 **不推荐** 类别，可以考虑以下优化方向：\n")
            f.write("- 调整 SAM3 模型的提示词策略\n")
            f.write("- 优化多视角渲染参数\n")
            f.write("- 改进后处理过滤和合并策略\n")
            f.write("- 增加特定类别的训练数据\n\n")
            
            f.write("### 3. 后续计划建议\n")
            f.write("基于评估结果，建议在 plan 模式中：\n")
            f.write("1. 选择前10-15个表现最好的类别进行深入测试\n")
            f.write("2. 对表现较差的类别进行针对性优化\n")
            f.write("3. 分析类别特征（几何复杂度、部件数量等）与性能的关系\n")
            f.write("4. 建立类别特定的配置参数\n\n")


def main():
    """主函数"""
    # 加载评估配置
    if not EVAL_CONFIG_PATH.exists():
        print(f"错误: 配置文件不存在: {EVAL_CONFIG_PATH}")
        print("请先创建配置文件 category_eval_config.yaml")
        sys.exit(1)
    
    eval_config = OmegaConf.load(str(EVAL_CONFIG_PATH))
    
    evaluator = CategoryAdaptabilityEvaluator(DATASET_DIR, CONFIG_PATH, EVAL_CONFIG_PATH)
    
    # 评估所有类别
    max_samples = eval_config.get("max_samples_per_category", 5)
    max_queries = eval_config.get("max_queries_per_sample", None)
    
    # 测试模式：只测试1个类别（Table，部件较多）
    test_mode = eval_config.get("test_mode", False)
    if test_mode:
        evaluator.logger.info("="*80)
        evaluator.logger.info("测试模式：只测试 Table 类别")
        evaluator.logger.info("="*80)
        
        # 只测试Table类别
        result = evaluator.evaluate_category(
            category="Table",
            max_samples=max_samples,
            max_queries_per_sample=max_queries,
            category_idx=1,
            total_categories=1
        )
        
        all_results = {
            "timestamp": datetime.now().isoformat(),
            "config": {
                "max_samples_per_category": max_samples,
                "max_queries_per_sample": max_queries,
                "test_mode": True
            },
            "categories": {"Table": result}
        }
    else:
        all_results = evaluator.evaluate_all_categories(
            max_samples_per_category=max_samples,
            max_queries_per_sample=max_queries
        )
    
    # 生成推荐
    recommendations = evaluator.generate_recommendations(all_results)
    
    # 保存结果
    evaluator.save_results(all_results, recommendations)
    
    # 打印摘要
    evaluator.logger.info("\n" + "="*80)
    evaluator.logger.info("评估完成")
    evaluator.logger.info("="*80)
    summary = recommendations["summary"]
    evaluator.logger.info(f"强烈推荐: {summary['highly_recommended']} 个类别")
    evaluator.logger.info(f"推荐: {summary['recommended']} 个类别")
    evaluator.logger.info(f"中等: {summary['moderate']} 个类别")
    evaluator.logger.info(f"不推荐: {summary['not_recommended']} 个类别")
    evaluator.logger.info(f"\n详细结果已保存到: {evaluator.output_dir}")


if __name__ == "__main__":
    main()


