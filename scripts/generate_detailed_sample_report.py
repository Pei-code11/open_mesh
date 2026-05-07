#!/usr/bin/env python3
"""
生成详细测试样例报告

目的：
1. 生成每个测试样例（样本）和每个查询词的详细结果报告
2. 包含所有评估指标、状态信息和错误信息
3. 生成 Markdown 报告和 CSV 数据文件
"""

import json
from pathlib import Path
from datetime import datetime

RESULTS_FILE = Path("/home/pjh/samesh/outputs/category_adaptability_eval/category_evaluation_results.json")
OUTPUT_DIR = Path("/home/pjh/samesh/outputs/category_adaptability_eval")

def generate_detailed_report():
    """生成详细的测试样例报告"""
    
    # 加载结果
    print(f"正在加载评估结果: {RESULTS_FILE}")
    with open(RESULTS_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    categories = data["evaluation"]["categories"]
    print(f"找到 {len(categories)} 个类别")
    
    # 生成 Markdown 报告
    report_lines = []
    report_lines.append("# 详细测试样例结果报告\n\n")
    report_lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    report_lines.append("## 报告说明\n\n")
    report_lines.append("本报告包含每个测试样例（样本）上每个查询词的详细评估结果。\n\n")
    report_lines.append("---\n\n")
    
    # CSV 数据行
    csv_lines = []
    csv_lines.append("category,model_id,complexity,query,iou,precision,recall,f1,num_pred,num_gt,status,error\n")
    
    # 按类别遍历
    for category_name in sorted(categories.keys()):
        category_data = categories[category_name]
        samples = category_data["samples"]
        
        report_lines.append(f"## {category_name} 类别\n\n")
        report_lines.append(f"**样本数量**: {len(samples)}\n\n")
        
        # 遍历每个样本
        for sample_idx, sample in enumerate(samples, 1):
            model_id = sample["model_id"]
            complexity = sample["complexity"]
            queries = sample["queries"]
            
            report_lines.append(f"### 样本 {sample_idx}: {model_id}\n\n")
            report_lines.append(f"- **Model ID**: {model_id}\n")
            report_lines.append(f"- **复杂度**: {complexity}\n")
            report_lines.append(f"- **查询数量**: {len(queries)}\n\n")
            
            # 创建查询结果表格
            report_lines.append("| 查询词 | IoU | Precision | Recall | F1 | 预测面数 | 真实面数 | 状态 |\n")
            report_lines.append("|--------|-----|-----------|--------|----|----------|----------|------|\n")
            
            # 遍历每个查询
            for query_data in queries:
                query = query_data["query"]
                status = query_data.get("status", "UNKNOWN")
                
                if status == "ERROR":
                    # 错误情况
                    error_msg = query_data.get("error", "Unknown error")
                    report_lines.append(
                        f"| {query} | - | - | - | - | - | - | **ERROR** |\n"
                    )
                    
                    # CSV 行
                    csv_lines.append(
                        f"{category_name},{model_id},{complexity},{query},"
                        f",,,,{status},\"{error_msg}\"\n"
                    )
                elif "metrics" in query_data:
                    # 成功情况
                    metrics = query_data["metrics"]
                    iou = metrics.get("iou", 0)
                    precision = metrics.get("precision", 0)
                    recall = metrics.get("recall", 0)
                    f1 = metrics.get("f1", 0)
                    num_pred = query_data.get("num_pred", 0)
                    num_gt = query_data.get("num_gt", 0)
                    
                    report_lines.append(
                        f"| {query} | {iou:.4f} | {precision:.4f} | {recall:.4f} | "
                        f"{f1:.4f} | {num_pred} | {num_gt} | {status} |\n"
                    )
                    
                    # CSV 行
                    csv_lines.append(
                        f"{category_name},{model_id},{complexity},{query},"
                        f"{iou:.6f},{precision:.6f},{recall:.6f},{f1:.6f},"
                        f"{num_pred},{num_gt},{status},\n"
                    )
                else:
                    # 未知状态
                    report_lines.append(
                        f"| {query} | - | - | - | - | - | - | {status} |\n"
                    )
                    
                    # CSV 行
                    csv_lines.append(
                        f"{category_name},{model_id},{complexity},{query},"
                        f",,,,{status},\n"
                    )
            
            # 如果有错误，显示错误详情
            error_queries = [q for q in queries if q.get("status") == "ERROR"]
            if error_queries:
                report_lines.append("\n#### 错误详情\n\n")
                for query_data in error_queries:
                    query = query_data["query"]
                    error_msg = query_data.get("error", "Unknown error")
                    report_lines.append(f"- **{query}**: {error_msg}\n")
            
            report_lines.append("\n---\n\n")
    
    # 保存 Markdown 报告
    report_file = OUTPUT_DIR / "detailed_sample_results.md"
    with open(report_file, 'w', encoding='utf-8') as f:
        f.writelines(report_lines)
    
    print(f"✅ Markdown 报告已保存到: {report_file}")
    
    # 保存 CSV 文件
    csv_file = OUTPUT_DIR / "detailed_sample_results.csv"
    with open(csv_file, 'w', encoding='utf-8') as f:
        f.writelines(csv_lines)
    
    print(f"✅ CSV 数据已保存到: {csv_file}")
    
    # 统计信息
    total_samples = sum(len(cat["samples"]) for cat in categories.values())
    total_queries = sum(
        len(query)
        for cat in categories.values()
        for sample in cat["samples"]
        for query in [sample["queries"]]
    )
    success_queries = sum(
        1
        for cat in categories.values()
        for sample in cat["samples"]
        for query_data in sample["queries"]
        if query_data.get("status") == "SUCCESS"
    )
    error_queries = sum(
        1
        for cat in categories.values()
        for sample in cat["samples"]
        for query_data in sample["queries"]
        if query_data.get("status") == "ERROR"
    )
    
    print("\n=== 统计摘要 ===")
    print(f"总类别数: {len(categories)}")
    print(f"总样本数: {total_samples}")
    print(f"总查询数: {total_queries}")
    print(f"成功查询: {success_queries}")
    print(f"错误查询: {error_queries}")

if __name__ == "__main__":
    generate_detailed_report()


