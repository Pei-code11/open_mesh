#!/usr/bin/env python3
"""
快速测试脚本 - 验证评估流程是否正常工作

只测试少量样本，用于快速验证脚本功能
"""

import sys
import json
from pathlib import Path
from omegaconf import OmegaConf

# 路径设置
DATASET_DIR = Path("/home/pjh/dataset/PartNet/test_dataset_v0.3.1")
SAMESH_DIR = Path("/home/pjh/samesh")
CONFIG_PATH = SAMESH_DIR / "configs/mesh_segmentation.yaml"
EVAL_CONFIG_PATH = SAMESH_DIR / "scripts/category_eval_config.yaml"

# 添加路径
sys.path.insert(0, str(DATASET_DIR))
sys.path.insert(0, str(SAMESH_DIR / "src"))
sys.path.insert(0, str(SAMESH_DIR / "scripts"))

from category_adaptability_eval_v031 import CategoryAdaptabilityEvaluator

if __name__ == "__main__":
    evaluator = CategoryAdaptabilityEvaluator(DATASET_DIR, CONFIG_PATH, EVAL_CONFIG_PATH)
    
    # 只测试一个类别的一个样本
    evaluator.logger.info("开始快速测试...")
    result = evaluator.evaluate_category(
        category="Table",
        max_samples=1,
        max_queries_per_sample=2,
        category_idx=1,
        total_categories=1
    )
    
    evaluator.logger.info("\n测试结果:")
    evaluator.logger.info(json.dumps(result, indent=2, ensure_ascii=False))
    
    if result.get("summary"):
        evaluator.logger.info("\n✅ 测试成功！类别汇总信息:")
        evaluator.logger.info(f"  样本数: {result['summary'].get('num_samples', 0)}")
        evaluator.logger.info(f"  查询数: {result['summary'].get('num_queries', 0)}")
        evaluator.logger.info(f"  Mean IoU: {result['summary'].get('mean_iou', 0.0):.4f}")
    else:
        evaluator.logger.warning("⚠️  测试未生成汇总信息，请检查评估流程")


