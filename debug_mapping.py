"""
调试工具：用于诊断2D到3D映射错误

使用方法：
1. 在sam_mesh.py的lift函数中添加调用此脚本的代码
2. 运行后检查生成的调试文件

面映射检验：
  from samesh.debug_mapping import validate_face_mapping
  report = validate_face_mapping(renders, num_faces=len(reference_tmesh.faces), output_dir='debug_mapping_output')
"""

import numpy as np
from pathlib import Path
from PIL import Image
import json


def validate_face_mapping(
    renders,
    num_faces=None,
    output_dir=None,
    view_indices=None,
    save_visualizations=True,
):
    """
    检验 2D face id 到 3D 面索引的映射是否正确。

    检查项：
    1. 各视图中 face id 是否均在 [0, num_faces-1] 或 -1（背景）
    2. 每个视图中，cmask 非零区域内的像素是否都有有效 face id（非 -1）
    3. 若提供 num_faces，校验所有 face id < num_faces
    4. 生成可视化：face id 分布、cmask 与 face 重叠率等

    Args:
        renders: 渲染结果 dict，需包含 'faces'（每像素 face id）、'cmasks'（2D 分割）
        num_faces: 参考网格的面数；若为 None，则用 renders['faces'] 中最大有效 face id + 1 推断
        output_dir: 调试输出目录，None 则不写文件
        view_indices: 要详细检查的视图下标列表，None 表示前 5 个视图
        save_visualizations: 是否保存可视化图

    Returns:
        report: dict，包含 passed(bool)、errors(list)、warnings(list)、stats(dict)、per_view(list)
    """
    report = {
        'passed': True,
        'errors': [],
        'warnings': [],
        'stats': {},
        'per_view': [],
    }
    output_dir = Path(output_dir) if output_dir else None
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)

    if 'faces' not in renders or not renders['faces']:
        report['passed'] = False
        report['errors'].append("renders 中缺少或为空 'faces'")
        return report

    faces_list = renders['faces']
    cmasks_list = renders.get('cmasks') or []
    n_views = len(faces_list)

    # 推断 num_faces
    all_valid_ids = []
    for fimg in faces_list:
        valid = fimg[fimg != -1]
        if valid.size > 0:
            all_valid_ids.extend(valid.ravel().tolist())
    inferred_max = max(all_valid_ids) + 1 if all_valid_ids else 0
    ref_num_faces = num_faces if num_faces is not None else inferred_max
    report['stats']['num_faces_ref'] = ref_num_faces
    report['stats']['num_faces_inferred_max'] = inferred_max

    if num_faces is None:
        report['warnings'].append(
            f"未提供 num_faces，使用渲染中最大 face id+1 作为参考: {inferred_max}"
        )

    # 全局：是否有超出范围或异常的 face id
    out_of_range = [f for f in all_valid_ids if f < 0 or f >= ref_num_faces]
    if out_of_range:
        report['passed'] = False
        unique_bad = sorted(set(out_of_range))[:20]
        report['errors'].append(
            f"存在无效 face id（应在 [0, {ref_num_faces - 1}]）："
            f"共 {len(out_of_range)} 个，示例: {unique_bad}"
        )
    report['stats']['total_valid_faceid_pixels'] = len(all_valid_ids)
    report['stats']['invalid_faceid_count'] = len(out_of_range)

    # 逐视图检查
    view_indices = view_indices if view_indices is not None else list(range(min(5, n_views)))
    for vi in view_indices:
        if vi >= n_views:
            continue
        faceid = np.asarray(faces_list[vi], dtype=np.int64)
        cmask = cmasks_list[vi] if vi < len(cmasks_list) else None

        view_report = {
            'view_idx': vi,
            'faceid_min': int(faceid.min()),
            'faceid_max': int(faceid.max()),
            'valid_pixels': int(np.sum(faceid != -1)),
            'out_of_range_count': 0,
            'mask_pixels': 0,
            'mask_with_valid_face': 0,
            'mask_with_invalid_face': 0,
            'unique_faces_in_mask': [],
            'ok': True,
        }

        valid_mask = (faceid >= 0) & (faceid < ref_num_faces)
        invalid_mask = (faceid != -1) & ~valid_mask
        view_report['out_of_range_count'] = int(np.sum(invalid_mask))
        if view_report['out_of_range_count'] > 0:
            report['passed'] = False
            view_report['ok'] = False

        if cmask is not None:
            mask_binary = (cmask != 0)
            view_report['mask_pixels'] = int(np.sum(mask_binary))
            in_mask = mask_binary & (faceid != -1) & valid_mask
            view_report['mask_with_valid_face'] = int(np.sum(in_mask))
            view_report['mask_with_invalid_face'] = int(np.sum(mask_binary & (faceid == -1)))
            if view_report['mask_pixels'] > 0:
                ratio = view_report['mask_with_valid_face'] / view_report['mask_pixels']
                if ratio < 0.9:
                    report['warnings'].append(
                        f"视图 {vi}: mask 区域中仅 {ratio*100:.1f}% 像素有有效 face id"
                    )
            unique_in_mask = np.unique(faceid[mask_binary])
            unique_in_mask = unique_in_mask[(unique_in_mask >= 0) & (unique_in_mask < ref_num_faces)]
            view_report['unique_faces_in_mask'] = unique_in_mask.tolist()[:50]

        report['per_view'].append(view_report)

        # 可视化
        if save_visualizations and output_dir and vi < 8:
            h, w = faceid.shape[:2]
            # face id 归一化图（有效区 0..num_faces-1 映射到 0-255）
            faceid_vis = np.zeros((h, w, 3), dtype=np.uint8)
            valid = (faceid >= 0) & (faceid < ref_num_faces)
            if np.any(valid):
                fmin, fmax = faceid[valid].min(), faceid[valid].max()
                span = max(fmax - fmin, 1)
                norm = ((faceid - fmin) / span * 255).astype(np.uint8)
                faceid_vis[valid, 0] = norm[valid]
                faceid_vis[valid, 1] = 255 - norm[valid]
                faceid_vis[valid, 2] = 128
            faceid_vis[faceid == -1] = [255, 255, 255]
            faceid_vis[invalid_mask] = [255, 0, 0]
            Image.fromarray(faceid_vis).save(output_dir / f'faceid_view{vi:02d}.png')

            if cmask is not None:
                overlay = np.zeros((h, w, 3), dtype=np.uint8)
                overlay[:, :, 0] = (cmask > 0).astype(np.uint8) * 255
                overlay[:, :, 1] = (faceid != -1).astype(np.uint8) * 255
                overlay[:, :, 2] = valid_mask.astype(np.uint8) * 255
                Image.fromarray(overlay).save(output_dir / f'cmask_faceid_view{vi:02d}.png')

    if output_dir:
        with open(output_dir / 'validate_face_mapping_report.json', 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    # 打印摘要
    print("[validate_face_mapping] 面映射检验结果:")
    print(f"  通过: {report['passed']}")
    print(f"  参考面数: {report['stats'].get('num_faces_ref', 'N/A')}")
    print(f"  无效 face id 像素数: {report['stats'].get('invalid_faceid_count', 0)}")
    for e in report['errors']:
        print(f"  错误: {e}")
    for w in report['warnings']:
        print(f"  警告: {w}")
    if output_dir:
        print(f"  报告与可视化已写入: {output_dir}")

    return report


def debug_face_mapping(renders, face2label_combined, face2label_consistent, output_dir):
    """
    调试face映射，生成可视化文件帮助诊断问题
    
    Args:
        renders: 渲染结果字典
        face2label_combined: 合并后的face2label字典
        face2label_consistent: 一致性处理后的face2label字典
        output_dir: 输出目录
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. 保存face2label的详细信息
    debug_info = {
        'face2label_combined': {str(k): dict(v) for k, v in face2label_combined.items()},
        'face2label_consistent': face2label_consistent,
        'total_faces': len(face2label_consistent),
    }
    
    with open(output_dir / 'face2label_debug.json', 'w') as f:
        json.dump(debug_info, f, indent=2)
    
    # 2. 分析每个面的投票情况
    vote_analysis = []
    for face, labels in face2label_combined.items():
        if len(labels) > 1:
            top_labels = labels.most_common(3)
            selected = face2label_consistent.get(face, None)
            vote_analysis.append({
                'face': int(face),
                'selected_label': int(selected) if selected is not None else None,
                'top_labels': [(int(l), int(c)) for l, c in top_labels],
                'total_votes': sum(labels.values()),
                'num_candidates': len(labels),
            })
    
    # 按总投票数排序
    vote_analysis.sort(key=lambda x: x['total_votes'], reverse=True)
    
    with open(output_dir / 'vote_analysis.json', 'w') as f:
        json.dump(vote_analysis, f, indent=2)
    
    print(f"Debug: Saved vote analysis for {len(vote_analysis)} faces with multiple candidates")
    
    # 3. 检查特定面的映射（例如，如果知道篮球应该在哪些面）
    # 这里需要用户提供篮球对应的label ID
    # 假设label 1是篮球
    basketball_label = 1  # 需要根据实际情况修改
    basketball_faces = [face for face, label in face2label_consistent.items() if label == basketball_label]
    print(f"Debug: Faces mapped to basketball label ({basketball_label}): {len(basketball_faces)}")
    print(f"Debug: Sample basketball faces: {sorted(basketball_faces)[:20]}")
    
    # 4. 可视化face ID分布（如果renders中有faces）
    if 'faces' in renders and len(renders['faces']) > 0:
        # 选择第一个视图
        faceid_img = renders['faces'][0]
        cmask_img = renders['cmasks'][0] if 'cmasks' in renders else None
        
        # 创建可视化
        # 显示face ID的范围
        valid_faceids = faceid_img[faceid_img != -1]
        if len(valid_faceids) > 0:
            print(f"Debug: Face ID range in first view: [{valid_faceids.min()}, {valid_faceids.max()}]")
            
            # 保存face ID图像（归一化到0-255）
            faceid_normalized = ((faceid_img - faceid_img.min()) / (faceid_img.max() - faceid_img.min() + 1e-8) * 255).astype(np.uint8)
            Image.fromarray(faceid_normalized).save(output_dir / 'faceid_visualization.png')
            
            # 如果有cmask，叠加显示
            if cmask_img is not None:
                # 创建叠加图像：红色=cmask区域，绿色=faceid区域
                overlay = np.zeros((*faceid_img.shape[:2], 3), dtype=np.uint8)
                overlay[:, :, 0] = (cmask_img > 0).astype(np.uint8) * 255  # 红色：cmask区域
                overlay[:, :, 1] = (faceid_img != -1).astype(np.uint8) * 255  # 绿色：faceid区域
                Image.fromarray(overlay).save(output_dir / 'cmask_faceid_overlay.png')
    
    return vote_analysis

def check_normal_mask_effect(renders, view_idx=0, label=1):
    """
    检查normal_mask对特定label的影响
    
    Args:
        renders: 渲染结果字典
        view_idx: 视图索引
        label: 要检查的label ID
    """
    from samesh.models.sam_mesh import norms_mask
    
    if 'norms' not in renders or 'poses' not in renders:
        print("Error: Missing norms or poses in renders")
        return
    
    norms = renders['norms'][view_idx]
    pose = renders['poses'][view_idx]
    cmask = renders['cmasks'][view_idx] if 'cmasks' in renders else None
    
    if cmask is None:
        print("Error: Missing cmask")
        return
    
    normal_mask = norms_mask(norms, pose)
    mask_only = (cmask == label)
    combined_mask = mask_only & normal_mask
    
    print(f"Debug: Normal mask effect for label {label} in view {view_idx}:")
    print(f"  Mask only pixels: {np.sum(mask_only)}")
    print(f"  Normal mask pixels: {np.sum(normal_mask)}")
    print(f"  Combined pixels: {np.sum(combined_mask)}")
    print(f"  Filtered out: {np.sum(mask_only) - np.sum(combined_mask)} pixels ({100*(np.sum(mask_only) - np.sum(combined_mask))/max(np.sum(mask_only),1):.1f}%)")
    
    # 可视化
    overlay = np.zeros((*norms.shape[:2], 3), dtype=np.uint8)
    overlay[:, :, 0] = (mask_only).astype(np.uint8) * 255  # 红色：原始mask
    overlay[:, :, 1] = (normal_mask).astype(np.uint8) * 255  # 绿色：normal_mask
    overlay[:, :, 2] = (combined_mask).astype(np.uint8) * 255  # 蓝色：组合后的mask
    
    output_path = Path(f'debug_normal_mask_view{view_idx}_label{label}.png')
    Image.fromarray(overlay).save(output_path)
    print(f"  Saved visualization to {output_path}")

if __name__ == '__main__':
    print("调试工具用法：")
    print("  1. 在 pipeline 中调用 validate_face_mapping 检验面映射：")
    print("     from samesh.debug_mapping import validate_face_mapping")
    print("     report = validate_face_mapping(renders, num_faces=len(ref_tmesh.faces), output_dir='debug_out')")
    print("  2. 或在 lift 前/后调用 debug_face_mapping 分析投票与一致性。")
    print("  3. check_normal_mask_effect(renders, view_idx=0, label=1) 检查法线过滤影响。")

