#!/usr/bin/env python3
"""
分析评估结果，找出表现最好和最差的查询词

目的：
1. 统计每个类别中每个查询词的表现
2. 找出表现最好和最差的查询词
3. 分析是否某些查询词拉低了整体分数
4. 计算排除最差查询词后的性能提升
"""

import json
from pathlib import Path
from collections import defaultdict
import numpy as np

RESULTS_FILE = Path("/home/pjh/samesh/outputs/category_adaptability_eval/category_evaluation_results.json")
OUTPUT_DIR = Path("/home/pjh/samesh/outputs/category_adaptability_eval")

def analyze_query_performance():
    """分析每个查询词的表现"""
    
    # 加载结果
    print(f"正在加载评估结果: {RESULTS_FILE}")
    with open(RESULTS_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    categories = data["evaluation"]["categories"]
    print(f"找到 {len(categories)} 个类别")
    
    # 统计每个类别中每个查询词的表现
    category_query_stats = {}
    all_query_stats = defaultdict(list)
    
    for category_name, category_data in categories.items():
        query_ious = defaultdict(list)
        query_errors = defaultdict(int)
        
        for sample in category_data["samples"]:
            for query_data in sample["queries"]:
                query = query_data["query"]
                
                if query_data.get("status") == "ERROR":
                    query_errors[query] += 1
                elif "metrics" in query_data:
                    iou = query_data["metrics"]["iou"]
                    query_ious[query].append(iou)
                    all_query_stats[query].append(iou)
        
        # 计算每个查询词的平均 IoU
        query_avg_ious = {}
        for query, ious in query_ious.items():
            if ious:
                query_avg_ious[query] = {
                    "mean_iou": np.mean(ious),
                    "std_iou": np.std(ious),
                    "count": len(ious),
                    "errors": query_errors.get(query, 0)
                }
        
        category_query_stats[category_name] = {
            "query_stats": query_avg_ious,
            "errors": dict(query_errors)
        }
    
    print(f"统计完成，开始生成报告...")
    
    # 生成分析报告
    report_lines = []
    report_lines.append("# 查询词表现详细分析报告\n\n")
    report_lines.append("## 分析目的\n\n")
    report_lines.append("找出每个类别中表现最好和最差的查询词，分析是否某些查询词拉低了整体分数。\n\n")
    
    # 按类别分析
    for category_name in sorted(categories.keys()):
        stats = category_query_stats[category_name]
        query_stats = stats["query_stats"]
        
        if not query_stats:
            continue
        
        report_lines.append(f"## {category_name} 类别\n\n")
        
        # 按平均 IoU 排序
        sorted_queries = sorted(
            query_stats.items(),
            key=lambda x: x[1]["mean_iou"],
            reverse=True
        )
        
        # 计算原始平均 IoU
        all_ious = []
        for query, stat in query_stats.items():
            all_ious.extend([stat["mean_iou"]] * stat["count"])
        original_mean = np.mean(all_ious) if all_ious else 0
        
        report_lines.append(f"**原始平均 IoU**: {original_mean:.4f}\n")
        report_lines.append(f"**查询词数量**: {len(query_stats)}\n\n")
        
        # 显示最好的查询词
        report_lines.append("### 表现最好的查询词 (Top 5)\n\n")
        report_lines.append("| 查询词 | 平均 IoU | 标准差 | 测试次数 | 错误次数 |\n")
        report_lines.append("|--------|----------|--------|----------|----------|\n")
        
        for query, stat in sorted_queries[:5]:
            report_lines.append(
                f"| {query} | {stat['mean_iou']:.4f} | {stat['std_iou']:.4f} | "
                f"{stat['count']} | {stat['errors']} |\n"
            )
        
        # 显示最差的查询词
        report_lines.append("\n### 表现最差的查询词 (Bottom 5)\n\n")
        report_lines.append("| 查询词 | 平均 IoU | 标准差 | 测试次数 | 错误次数 |\n")
        report_lines.append("|--------|----------|--------|----------|----------|\n")
        
        for query, stat in sorted_queries[-5:]:
            report_lines.append(
                f"| {query} | {stat['mean_iou']:.4f} | {stat['std_iou']:.4f} | "
                f"{stat['count']} | {stat['errors']} |\n"
            )
        
        # 分析排除最差查询词后的影响
        if len(sorted_queries) > 1:
            # 排除最差的 20% 查询词
            exclude_count = max(1, int(len(sorted_queries) * 0.2))
            excluded_queries = [q for q, _ in sorted_queries[-exclude_count:]]
            
            filtered_ious = []
            for query, stat in query_stats.items():
                if query not in excluded_queries:
                    filtered_ious.extend([stat["mean_iou"]] * stat["count"])
            
            if filtered_ious:
                filtered_mean = np.mean(filtered_ious)
                improvement = filtered_mean - original_mean
                improvement_pct = (improvement / original_mean * 100) if original_mean > 0 else 0
                
                report_lines.append(f"\n### 排除最差查询词后的影响\n\n")
                report_lines.append(f"- **排除的查询词数量**: {exclude_count}\n")
                report_lines.append(f"- **排除的查询词**: {', '.join(excluded_queries)}\n")
                report_lines.append(f"- **排除后平均 IoU**: {filtered_mean:.4f}\n")
                report_lines.append(f"- **提升**: {improvement:.4f} ({improvement_pct:+.2f}%)\n")
        
        # 显示错误统计
        if stats["errors"]:
            report_lines.append(f"\n### 错误统计\n\n")
            report_lines.append("| 查询词 | 错误次数 |\n")
            report_lines.append("|--------|----------|\n")
            for query, error_count in sorted(stats["errors"].items(), key=lambda x: x[1], reverse=True):
                report_lines.append(f"| {query} | {error_count} |\n")
        
        report_lines.append("\n---\n\n")
    
    # 全局查询词统计
    report_lines.append("## 全局查询词表现统计\n\n")
    report_lines.append("### 所有类别中表现最好和最差的查询词\n\n")
    
    # 计算全局平均
    global_query_means = {}
    for query, ious in all_query_stats.items():
        if ious:
            global_query_means[query] = {
                "mean_iou": np.mean(ious),
                "count": len(ious)
            }
    
    # 排序
    sorted_global = sorted(
        global_query_means.items(),
        key=lambda x: x[1]["mean_iou"],
        reverse=True
    )
    
    report_lines.append("#### Top 20 查询词\n\n")
    report_lines.append("| 查询词 | 全局平均 IoU | 测试次数 |\n")
    report_lines.append("|--------|--------------|----------|\n")
    for query, stat in sorted_global[:20]:
        report_lines.append(f"| {query} | {stat['mean_iou']:.4f} | {stat['count']} |\n")
    
    report_lines.append("\n#### Bottom 20 查询词\n\n")
    report_lines.append("| 查询词 | 全局平均 IoU | 测试次数 |\n")
    report_lines.append("|--------|--------------|----------|\n")
    for query, stat in sorted_global[-20:]:
        report_lines.append(f"| {query} | {stat['mean_iou']:.4f} | {stat['count']} |\n")
    
    # 保存报告
    report_file = OUTPUT_DIR / "query_performance_analysis.md"
    with open(report_file, 'w', encoding='utf-8') as f:
        f.writelines(report_lines)
    
    print(f"✅ 分析报告已保存到: {report_file}")
    
    # 生成 CSV 文件，方便进一步分析
    csv_lines = ["category,query,mean_iou,std_iou,count,errors\n"]
    for category_name, stats in category_query_stats.items():
        for query, stat in stats["query_stats"].items():
            csv_lines.append(
                f"{category_name},{query},{stat['mean_iou']:.4f},"
                f"{stat['std_iou']:.4f},{stat['count']},{stat['errors']}\n"
            )
    
    csv_file = OUTPUT_DIR / "query_performance_detail.csv"
    with open(csv_file, 'w', encoding='utf-8') as f:
        f.writelines(csv_lines)
    
    print(f"✅ 详细数据已保存到: {csv_file}")
    
    # 打印摘要
    print("\n=== 分析摘要 ===")
    print(f"总类别数: {len(category_query_stats)}")
    print(f"总查询词数: {len(global_query_means)}")
    if sorted_global:
        print(f"最佳查询词: {sorted_global[0][0]} (IoU: {sorted_global[0][1]['mean_iou']:.4f})")
        print(f"最差查询词: {sorted_global[-1][0]} (IoU: {sorted_global[-1][1]['mean_iou']:.4f})")

if __name__ == "__main__":
    analyze_query_performance()


