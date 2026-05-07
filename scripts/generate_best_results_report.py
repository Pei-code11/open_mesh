#!/usr/bin/env python3
"""
生成最佳测试结果报告

目的：
展示表现最好的测试样例和查询结果
"""

import csv
from pathlib import Path
from datetime import datetime

CSV_FILE = Path("/home/pjh/samesh/outputs/category_adaptability_eval/detailed_sample_results.csv")
OUTPUT_DIR = Path("/home/pjh/samesh/outputs/category_adaptability_eval")

def generate_best_results_report():
    """生成最佳结果报告"""
    
    print(f"正在加载数据: {CSV_FILE}")
    
    # 读取所有成功的结果
    results = []
    with open(CSV_FILE, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['status'] == 'SUCCESS' and row['iou']:
                try:
                    iou = float(row['iou'])
                    precision = float(row['precision']) if row['precision'] else 0
                    recall = float(row['recall']) if row['recall'] else 0
                    f1 = float(row['f1']) if row['f1'] else 0
                    results.append({
                        'category': row['category'],
                        'model_id': row['model_id'],
                        'complexity': row['complexity'],
                        'query': row['query'],
                        'iou': iou,
                        'precision': precision,
                        'recall': recall,
                        'f1': f1,
                        'num_pred': int(row['num_pred']) if row['num_pred'] else 0,
                        'num_gt': int(row['num_gt']) if row['num_gt'] else 0
                    })
                except (ValueError, KeyError):
                    continue
    
    print(f"找到 {len(results)} 个成功的结果")
    
    # 按 IoU 排序
    results.sort(key=lambda x: x['iou'], reverse=True)
    
    # 生成报告
    report_lines = []
    report_lines.append("# 最佳测试结果报告\n\n")
    report_lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    report_lines.append("## 报告说明\n\n")
    report_lines.append("本报告展示表现最好的测试样例和查询结果，按 IoU 降序排列。\n\n")
    report_lines.append("---\n\n")
    
    # Top 50 结果
    report_lines.append("## Top 50 最佳结果\n\n")
    report_lines.append("| 排名 | 类别 | 样本ID | 复杂度 | 查询词 | IoU | Precision | Recall | F1 | 预测面数 | 真实面数 |\n")
    report_lines.append("|------|------|--------|--------|--------|-----|-----------|--------|----|----------|----------|\n")
    
    for idx, result in enumerate(results[:50], 1):
        report_lines.append(
            f"| {idx} | {result['category']} | {result['model_id']} | {result['complexity']} | "
            f"{result['query']} | {result['iou']:.4f} | {result['precision']:.4f} | "
            f"{result['recall']:.4f} | {result['f1']:.4f} | {result['num_pred']} | {result['num_gt']} |\n"
        )
    
    # 按类别统计最佳结果
    report_lines.append("\n---\n\n")
    report_lines.append("## 各类别最佳结果\n\n")
    
    category_best = {}
    for result in results:
        category = result['category']
        if category not in category_best or result['iou'] > category_best[category]['iou']:
            category_best[category] = result
    
    # 按 IoU 排序
    sorted_categories = sorted(category_best.items(), key=lambda x: x[1]['iou'], reverse=True)
    
    report_lines.append("| 类别 | 样本ID | 复杂度 | 查询词 | IoU | Precision | Recall | F1 |\n")
    report_lines.append("|------|--------|--------|--------|-----|-----------|--------|----|\n")
    
    for category, result in sorted_categories:
        report_lines.append(
            f"| {category} | {result['model_id']} | {result['complexity']} | {result['query']} | "
            f"{result['iou']:.4f} | {result['precision']:.4f} | {result['recall']:.4f} | {result['f1']:.4f} |\n"
        )
    
    # 完美结果（IoU = 1.0）
    perfect_results = [r for r in results if r['iou'] >= 1.0]
    if perfect_results:
        report_lines.append("\n---\n\n")
        report_lines.append("## 完美结果 (IoU = 1.0)\n\n")
        report_lines.append("| 类别 | 样本ID | 复杂度 | 查询词 | IoU | Precision | Recall | F1 |\n")
        report_lines.append("|------|--------|--------|--------|-----|-----------|--------|----|\n")
        
        for result in perfect_results:
            report_lines.append(
                f"| {result['category']} | {result['model_id']} | {result['complexity']} | {result['query']} | "
                f"{result['iou']:.4f} | {result['precision']:.4f} | {result['recall']:.4f} | {result['f1']:.4f} |\n"
            )
    
    # 优秀结果（IoU >= 0.9）
    excellent_results = [r for r in results if 0.9 <= r['iou'] < 1.0]
    if excellent_results:
        report_lines.append("\n---\n\n")
        report_lines.append(f"## 优秀结果 (0.9 ≤ IoU < 1.0) - 共 {len(excellent_results)} 个\n\n")
        report_lines.append("| 类别 | 样本ID | 复杂度 | 查询词 | IoU | Precision | Recall | F1 |\n")
        report_lines.append("|------|--------|--------|--------|-----|-----------|--------|----|\n")
        
        for result in excellent_results:
            report_lines.append(
                f"| {result['category']} | {result['model_id']} | {result['complexity']} | {result['query']} | "
                f"{result['iou']:.4f} | {result['precision']:.4f} | {result['recall']:.4f} | {result['f1']:.4f} |\n"
            )
    
    # 统计摘要
    report_lines.append("\n---\n\n")
    report_lines.append("## 统计摘要\n\n")
    report_lines.append(f"- **总成功结果数**: {len(results)}\n")
    report_lines.append(f"- **完美结果数 (IoU = 1.0)**: {len(perfect_results)}\n")
    report_lines.append(f"- **优秀结果数 (IoU ≥ 0.9)**: {len(excellent_results)}\n")
    report_lines.append(f"- **良好结果数 (0.7 ≤ IoU < 0.9)**: {len([r for r in results if 0.7 <= r['iou'] < 0.9])}\n")
    report_lines.append(f"- **中等结果数 (0.5 ≤ IoU < 0.7)**: {len([r for r in results if 0.5 <= r['iou'] < 0.7])}\n")
    report_lines.append(f"- **最高 IoU**: {results[0]['iou']:.4f} ({results[0]['category']} - {results[0]['query']})\n")
    
    # 保存报告
    report_file = OUTPUT_DIR / "best_results_report.md"
    with open(report_file, 'w', encoding='utf-8') as f:
        f.writelines(report_lines)
    
    print(f"✅ 最佳结果报告已保存到: {report_file}")
    
    # 打印摘要
    print("\n=== 最佳结果摘要 ===")
    print(f"总成功结果: {len(results)}")
    print(f"完美结果 (IoU = 1.0): {len(perfect_results)}")
    print(f"优秀结果 (IoU ≥ 0.9): {len(excellent_results)}")
    if results:
        print(f"\nTop 5 结果:")
        for idx, result in enumerate(results[:5], 1):
            print(f"  {idx}. {result['category']} - {result['query']} (IoU: {result['iou']:.4f})")

if __name__ == "__main__":
    generate_best_results_report()


