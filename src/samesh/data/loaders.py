from pathlib import Path

import numpy as np
import pandas as pd
import trimesh
from trimesh.base import Trimesh, ColorVisuals, Scene

from samesh.data.common import NumpyTensor
from samesh.utils.mesh import transform, norm_mesh, norm_scene, handle_pose

from trimesh.scene import transforms


COLORS = {
    'material_diffuse' : np.array([102, 102, 102, 255], dtype=np.uint8),
    'material_ambient' : np.array([ 64,  64,  64, 255], dtype=np.uint8),
    'material_specular': np.array([197, 197, 197, 255], dtype=np.uint8),
}


def texture_to_colors(source: Trimesh | Scene, visual_kind='face'):
    """
    将纹理转换为顶点颜色或面颜色，避免 OpenGL 纹理加载问题。
    这对于 EGL 平台特别有用，因为 OpenGL 纹理加载可能失败。
    
    优先使用面颜色，因为面的数量通常少于顶点，且更稳定。
    """
    from trimesh.visual import TextureVisuals
    from PIL import Image as PILImage
    import numpy as np
    
    def convert_texture_to_colors(geom: Trimesh):
        """将单个网格的纹理转换为颜色"""
        # 检查是否有纹理
        if not isinstance(geom.visual, TextureVisuals):
            # 如果没有纹理，创建一个默认的 ColorVisuals（白色）
            geom.visual = ColorVisuals()
            if visual_kind == 'face':
                geom.visual.face_colors = np.ones((len(geom.faces), 4), dtype=np.uint8) * 255
            else:
                geom.visual.vertex_colors = np.ones((len(geom.vertices), 4), dtype=np.uint8) * 255
            return geom
        
        # 获取纹理图像
        texture_image = None
        if geom.visual.material is not None:
            texture_image = geom.visual.material.image
            print(f"Debug: Found texture image in material: type={type(texture_image)}, size={getattr(texture_image, 'size', 'N/A')}")
        else:
            print(f"Debug: No material found in visual")
        
        if texture_image is None:
            # 没有纹理图像，创建默认颜色
            print(f"Warning: No texture image found. Using default white colors.")
            geom.visual = ColorVisuals()
            if visual_kind == 'face':
                geom.visual.face_colors = np.ones((len(geom.faces), 4), dtype=np.uint8) * 255
            else:
                geom.visual.vertex_colors = np.ones((len(geom.vertices), 4), dtype=np.uint8) * 255
            return geom
        
        # 转换纹理图像为 numpy 数组
        if isinstance(texture_image, PILImage.Image):
            texture_array = np.array(texture_image)
            print(f"Debug: Converted PIL Image to array: shape={texture_array.shape}, dtype={texture_array.dtype}, min={texture_array.min()}, max={texture_array.max()}")
        else:
            texture_array = np.array(texture_image)
            print(f"Debug: Converted texture to array: shape={texture_array.shape}, dtype={texture_array.dtype}, min={texture_array.min()}, max={texture_array.max()}")
        
        # 获取 UV 坐标
        uv = None
        if hasattr(geom.visual, 'uv') and geom.visual.uv is not None:
            uv = geom.visual.uv
        
        if uv is None or len(uv) == 0:
            # 没有 UV 坐标，创建默认颜色
            print(f"Warning: Mesh has texture but no UV coordinates. Using default colors.")
            geom.visual = ColorVisuals()
            if visual_kind == 'face':
                geom.visual.face_colors = np.ones((len(geom.faces), 4), dtype=np.uint8) * 255
            else:
                geom.visual.vertex_colors = np.ones((len(geom.vertices), 4), dtype=np.uint8) * 255
            return geom
        
        # 确保 UV 坐标数量匹配顶点数量
        if len(uv) != len(geom.vertices):
            print(f"Warning: UV coordinates count ({len(uv)}) doesn't match vertices count ({len(geom.vertices)}). Using default colors.")
            geom.visual = ColorVisuals()
            if visual_kind == 'face':
                geom.visual.face_colors = np.ones((len(geom.faces), 4), dtype=np.uint8) * 255
            else:
                geom.visual.vertex_colors = np.ones((len(geom.vertices), 4), dtype=np.uint8) * 255
            return geom
        
        texture_h, texture_w = texture_array.shape[:2]
        
        # 将 UV 坐标转换为纹理像素坐标（注意：V 坐标需要翻转，因为图像坐标系和 UV 坐标系不同）
        u_coords = (uv[:, 0] * (texture_w - 1)).astype(int).clip(0, texture_w - 1)
        v_coords = ((1.0 - uv[:, 1]) * (texture_h - 1)).astype(int).clip(0, texture_h - 1)  # 翻转 V 坐标
        
        # 从纹理中采样颜色
        if texture_array.ndim == 3:
            vertex_colors = texture_array[v_coords, u_coords]
        else:
            # 灰度图，转换为 RGB
            vertex_colors = np.stack([texture_array[v_coords, u_coords]] * 3, axis=-1)
        
        print(f"Debug: Sampled vertex colors from texture: shape={vertex_colors.shape}, dtype={vertex_colors.dtype}, min={vertex_colors.min()}, max={vertex_colors.max()}, mean={vertex_colors.mean():.2f}")
        
        # 确保颜色值在 0-255 范围内
        if vertex_colors.max() <= 1.0:
            vertex_colors = (vertex_colors * 255).astype(np.uint8)
            print(f"Debug: Converted from 0-1 range to 0-255: min={vertex_colors.min()}, max={vertex_colors.max()}, mean={vertex_colors.mean():.2f}")
        else:
            vertex_colors = vertex_colors.astype(np.uint8)
            print(f"Debug: Already in 0-255 range: min={vertex_colors.min()}, max={vertex_colors.max()}, mean={vertex_colors.mean():.2f}")
        
        # 如果是 RGBA，只取 RGB；如果是 RGB，添加 alpha 通道
        if vertex_colors.shape[1] == 4:
            vertex_colors = vertex_colors[:, :3]
        elif vertex_colors.shape[1] == 3:
            pass  # 已经是 RGB
        else:
            # 灰度或其他格式，转换为 RGB
            vertex_colors = np.stack([vertex_colors[:, 0]] * 3, axis=-1)
        
        # 确保顶点颜色数量与顶点数量完全匹配
        num_vertices = len(geom.vertices)
        if len(vertex_colors) != num_vertices:
            print(f"Warning: Vertex colors count ({len(vertex_colors)}) doesn't match vertices count ({num_vertices}). Adjusting...")
            if len(vertex_colors) < num_vertices:
                # 如果颜色数量少于顶点数量，用最后一个颜色填充
                last_color = vertex_colors[-1:] if len(vertex_colors) > 0 else np.array([[255, 255, 255]], dtype=np.uint8)
                vertex_colors = np.vstack([vertex_colors, np.tile(last_color, (num_vertices - len(vertex_colors), 1))])
            else:
                # 如果颜色数量多于顶点数量，截断
                vertex_colors = vertex_colors[:num_vertices]
        
        # 检查面的索引是否在有效范围内
        if len(geom.faces) > 0:
            max_face_index = geom.faces.max()
            if max_face_index >= num_vertices:
                print(f"Warning: Face indices exceed vertex count (max face index: {max_face_index}, vertices: {num_vertices}). This may cause issues.")
        
        # 创建新的 ColorVisuals，完全移除纹理信息
        # 重要：完全清除 material 信息，避免 pyrender 尝试加载纹理
        geom.visual = ColorVisuals()
        if hasattr(geom, 'visual') and hasattr(geom.visual, 'material'):
            geom.visual.material = None
        
        # 确保顶点颜色数量与顶点数量完全匹配（再次检查）
        if len(vertex_colors) != num_vertices:
            print(f"Error: Vertex colors count ({len(vertex_colors)}) still doesn't match vertices count ({num_vertices}) after adjustment.")
            # 使用默认颜色
            vertex_colors = np.ones((num_vertices, 3), dtype=np.uint8) * 255
        
        # 关键修复：确保面的索引在有效范围内（必须在设置颜色之前）
        # pyrender 使用 vc[mesh.faces] 访问顶点颜色，所以索引必须 < len(vertex_colors)
        if len(geom.faces) > 0:
            max_face_idx = geom.faces.max()
            min_face_idx = geom.faces.min()
            # 索引范围应该是 [0, num_vertices-1]，所以 max_face_idx 必须 < num_vertices
            if max_face_idx >= num_vertices or min_face_idx < 0:
                print(f"Warning: Face indices out of range (min: {min_face_idx}, max: {max_face_idx}, vertices: {num_vertices}). Clipping face indices...")
                # 裁剪面的索引到有效范围 [0, num_vertices-1]
                geom.faces = np.clip(geom.faces, 0, num_vertices - 1)
                # 验证裁剪后的索引
                new_max = geom.faces.max()
                new_min = geom.faces.min()
                if new_max >= num_vertices or new_min < 0:
                    print(f"Error: After clipping, face indices still out of range (min: {new_min}, max: {new_max}). Removing invalid faces...")
                    # 移除包含无效索引的面（所有三个顶点索引都必须在有效范围内）
                    valid_mask = (geom.faces < num_vertices).all(axis=1) & (geom.faces >= 0).all(axis=1)
                    num_invalid = np.sum(~valid_mask)
                    if num_invalid > 0:
                        print(f"Removing {num_invalid} invalid faces...")
                        geom.faces = geom.faces[valid_mask]
                    if len(geom.faces) == 0:
                        print(f"Error: All faces removed. Using default colors.")
                        geom.visual = ColorVisuals()
                        geom.visual.face_colors = np.ones((1, 4), dtype=np.uint8) * 255
                        return geom
                else:
                    print(f"Successfully clipped face indices to range [0, {num_vertices-1}]")
        
        if visual_kind == 'face':
            # 将顶点颜色转换为面颜色（取面的第一个顶点颜色）
            # 使用每个面的第一个顶点颜色作为面颜色
            # 再次确保面的索引在有效范围内（在访问 vertex_colors 之前）
            if len(geom.faces) > 0:
                if geom.faces.max() >= len(vertex_colors) or geom.faces.min() < 0:
                    print(f"Error: Face indices out of range when accessing vertex colors. This should not happen after clipping.")
                    # 紧急修复：再次裁剪
                    geom.faces = np.clip(geom.faces, 0, len(vertex_colors) - 1)
            face_colors = vertex_colors[geom.faces[:, 0]]
            # 确保是 RGBA 格式（pyrender 可能需要）
            if face_colors.shape[1] == 3:
                alpha = np.ones((len(face_colors), 1), dtype=np.uint8) * 255
                face_colors = np.concatenate([face_colors, alpha], axis=1)
            geom.visual.face_colors = face_colors
            print(f"Set {len(face_colors)} face colors (from texture) for {num_vertices} vertices")
            print(f"Debug: Face colors stats - shape={face_colors.shape}, dtype={face_colors.dtype}, min={face_colors.min()}, max={face_colors.max()}, mean={face_colors.mean():.2f}")
            # 检查是否有非白色颜色
            non_white_mask = (face_colors[:, :3] != 255).any(axis=1)
            num_non_white = np.sum(non_white_mask)
            print(f"Debug: {num_non_white}/{len(face_colors)} faces have non-white colors")
            if num_non_white > 0:
                print(f"Debug: Non-white face colors sample: {face_colors[non_white_mask][:5]}")
        else:
            # 使用顶点颜色（pyrender 可能更支持顶点颜色）
            # 但需要确保面的索引在有效范围内，因为 pyrender 会通过 vc[mesh.faces] 访问
            # 再次验证面的索引（在设置顶点颜色之后，但在返回之前）
            if len(geom.faces) > 0:
                max_idx = geom.faces.max()
                min_idx = geom.faces.min()
                if max_idx >= num_vertices or min_idx < 0:
                    print(f"Error: Face indices still out of range after clipping (min: {min_idx}, max: {max_idx}, vertices: {num_vertices}). Final fix...")
                    # 最终修复：再次裁剪面的索引
                    geom.faces = np.clip(geom.faces, 0, num_vertices - 1)
                    # 如果仍有问题，移除无效面
                    if geom.faces.max() >= num_vertices:
                        valid_mask = (geom.faces < num_vertices).all(axis=1) & (geom.faces >= 0).all(axis=1)
                        num_invalid = np.sum(~valid_mask)
                        if num_invalid > 0:
                            print(f"Removing {num_invalid} invalid faces as final fix...")
                            geom.faces = geom.faces[valid_mask]
            
            if vertex_colors.shape[1] == 3:
                alpha = np.ones((len(vertex_colors), 1), dtype=np.uint8) * 255
                vertex_colors = np.concatenate([vertex_colors, alpha], axis=1)
            geom.visual.vertex_colors = vertex_colors
            print(f"Set {len(vertex_colors)} vertex colors (from texture) for {num_vertices} vertices, {len(geom.faces)} faces (max face idx: {geom.faces.max() if len(geom.faces) > 0 else 'N/A'})")
            # 最终验证：确保所有面的索引都在有效范围内
            if len(geom.faces) > 0:
                max_idx = geom.faces.max()
                if max_idx >= len(vertex_colors):
                    print(f"CRITICAL ERROR: Face indices ({max_idx}) still exceed vertex colors count ({len(vertex_colors)}) after all fixes!")
                    raise ValueError(f"Face indices out of range: max face index {max_idx} >= vertex count {len(vertex_colors)}")
        
        # 确保没有残留的纹理信息
        if hasattr(geom, 'visual') and hasattr(geom.visual, 'uv'):
            geom.visual.uv = None
        
        return geom
    
    if isinstance(source, trimesh.Scene):
        for name, geom in source.geometry.items():
            source.geometry[name] = convert_texture_to_colors(geom.copy())
    elif isinstance(source, trimesh.Trimesh):
        source = convert_texture_to_colors(source.copy())
    else:
        raise ValueError(f'Invalid source type {type(source)}')
    
    return source


def remove_texture(source: Trimesh | Scene, material='material_diffuse', visual_kind='face'):
    """
    Remove texture from mesh or scene.
    """
    def assign(visual, color):
        """
        Helper function to assign color to visual given visual kind.
        """
        if visual_kind == 'face':
            visual.face_colors = color
        elif visual_kind == 'vertex':
            visual.vertex_colors = color
        else:
            raise ValueError(f'Invalid visual kind {visual_kind}.')

    if isinstance(source, trimesh.Scene):
        for _, geom in source.geometry.items():
            geom.visual = ColorVisuals()
            assign(geom.visual, COLORS[material])
    else:
        source.visual = ColorVisuals()
        assign(source.visual, COLORS[material])
    return source


def scene2scene_no_transform(scene: Scene) -> Scene:
    """

    NOTE:: in place operation that consumes scene.
    """
    for name, geom in scene.geometry.items():
        if name in scene.graph:
            pose, _ = scene.graph[name]
            pose = handle_pose(pose)
            geom.vertices = transform(pose, geom.vertices)
        scene.graph[name] = np.eye(4)
    return scene


def scene2mesh(scene: Scene, process=True) -> Trimesh:
    """
    """
    if len(scene.geometry) == 0:
        mesh = None  # empty scene
    else:
        data = []
        for name, geom in scene.geometry.items():
            if name in scene.graph:
                pose, _ = scene.graph[name]
                pose = handle_pose(pose)
                vertices = transform(pose, geom.vertices)
            else:
                vertices = geom.vertices
            
            # 关键修复：process=True 可能会移除无效面，导致面数量变化
            # 我们需要先创建一个临时的 Trimesh（不带 visual）来获取实际的面数量
            # 然后根据实际的面数量来修复 visual 信息
            temp_mesh = Trimesh(vertices=vertices, faces=geom.faces, process=process)
            actual_num_faces = len(temp_mesh.faces)
            actual_num_vertices = len(temp_mesh.vertices)
            
            # 修复 visual 信息：根据实际的面/顶点数量来调整颜色数量
            fixed_visual = None
            if hasattr(geom, 'visual') and geom.visual is not None:
                # 创建一个新的 ColorVisuals
                fixed_visual = ColorVisuals()
                
                # 处理面颜色（必须在处理顶点颜色之前，因为 trimesh 会检查 face_colors 的形状）
                face_colors = None
                try:
                    if hasattr(geom.visual, 'face_colors') and geom.visual.face_colors is not None:
                        original_face_colors = geom.visual.face_colors
                        # 确保是 numpy 数组
                        if not isinstance(original_face_colors, np.ndarray):
                            original_face_colors = np.array(original_face_colors)
                        # 确保形状正确 (n, 4)
                        if original_face_colors.ndim == 1:
                            # 如果是 1D，假设是 RGBA，需要 reshape
                            if len(original_face_colors) == 4:
                                original_face_colors = original_face_colors.reshape(1, 4)
                            else:
                                # 无法处理，设为 None
                                original_face_colors = None
                        elif original_face_colors.ndim == 2:
                            # 如果是 2D，确保是 (n, 4) 格式
                            if original_face_colors.shape[1] == 3:
                                # RGB，添加 alpha 通道
                                alpha = np.ones((original_face_colors.shape[0], 1), dtype=original_face_colors.dtype) * 255
                                original_face_colors = np.concatenate([original_face_colors, alpha], axis=1)
                            elif original_face_colors.shape[1] != 4:
                                # 形状不正确，设为 None
                                original_face_colors = None
                        else:
                            # 维度不正确，设为 None
                            original_face_colors = None
                        
                        if original_face_colors is not None:
                            if len(original_face_colors) == actual_num_faces:
                                # 数量匹配，直接使用
                                face_colors = original_face_colors
                            elif len(original_face_colors) > actual_num_faces:
                                # 截断（process 移除了无效面）
                                face_colors = original_face_colors[:actual_num_faces]
                            else:
                                # 填充（不应该发生，但为了安全）
                                last_color = original_face_colors[-1:] if len(original_face_colors) > 0 else np.array([[255, 255, 255, 255]], dtype=np.uint8)
                                face_colors = np.vstack([original_face_colors, np.tile(last_color, (actual_num_faces - len(original_face_colors), 1))])
                            
                            # 确保数据类型和范围正确
                            if face_colors.dtype != np.uint8:
                                face_colors = np.clip(face_colors, 0, 255).astype(np.uint8)
                            
                            fixed_visual.face_colors = face_colors
                except Exception as e:
                    # 如果处理面颜色时出错，记录警告但继续
                    print(f"Warning: Failed to process face_colors for geometry '{name}': {e}")
                    face_colors = None
                
                # 处理顶点颜色（在 face_colors 修复之后，避免 trimesh 内部检查出错）
                # 关键：必须先设置 face_colors，否则访问 vertex_colors 时会检查 face_colors 的形状
                vertex_colors = None
                try:
                    # 只有在 face_colors 已经正确设置后，才能安全访问 vertex_colors
                    if hasattr(geom.visual, 'vertex_colors'):
                        try:
                            # 尝试访问 vertex_colors（可能会因为 face_colors 形状不正确而失败）
                            original_vertex_colors = geom.visual.vertex_colors
                            # 确保是 numpy 数组
                            if not isinstance(original_vertex_colors, np.ndarray):
                                original_vertex_colors = np.array(original_vertex_colors)
                            # 确保形状正确 (n, 4)
                            if original_vertex_colors.ndim == 1:
                                # 如果是 1D，假设是 RGBA，需要 reshape
                                if len(original_vertex_colors) == 4:
                                    original_vertex_colors = original_vertex_colors.reshape(1, 4)
                                else:
                                    # 无法处理，设为 None
                                    original_vertex_colors = None
                            elif original_vertex_colors.ndim == 2:
                                # 如果是 2D，确保是 (n, 4) 格式
                                if original_vertex_colors.shape[1] == 3:
                                    # RGB，添加 alpha 通道
                                    alpha = np.ones((original_vertex_colors.shape[0], 1), dtype=original_vertex_colors.dtype) * 255
                                    original_vertex_colors = np.concatenate([original_vertex_colors, alpha], axis=1)
                                elif original_vertex_colors.shape[1] != 4:
                                    # 形状不正确，设为 None
                                    original_vertex_colors = None
                            else:
                                # 维度不正确，设为 None
                                original_vertex_colors = None
                            
                            if original_vertex_colors is not None:
                                if len(original_vertex_colors) == actual_num_vertices:
                                    # 数量匹配，直接使用
                                    vertex_colors = original_vertex_colors
                                elif len(original_vertex_colors) > actual_num_vertices:
                                    # 截断（process 移除了未使用的顶点）
                                    vertex_colors = original_vertex_colors[:actual_num_vertices]
                                else:
                                    # 填充（不应该发生，但为了安全）
                                    last_color = original_vertex_colors[-1:] if len(original_vertex_colors) > 0 else np.array([[255, 255, 255, 255]], dtype=np.uint8)
                                    vertex_colors = np.vstack([original_vertex_colors, np.tile(last_color, (actual_num_vertices - len(original_vertex_colors), 1))])
                                
                                # 确保数据类型和范围正确
                                if vertex_colors.dtype != np.uint8:
                                    vertex_colors = np.clip(vertex_colors, 0, 255).astype(np.uint8)
                                
                                fixed_visual.vertex_colors = vertex_colors
                        except ValueError as e:
                            # face_colors 形状不正确，无法访问 vertex_colors
                            # 这种情况下，我们只能忽略 vertex_colors
                            if "face colors incorrect shape" in str(e).lower():
                                print(f"Warning: Cannot access vertex_colors due to incorrect face_colors shape for geometry '{name}'. Skipping vertex_colors.")
                            else:
                                raise
                except Exception as e:
                    # 如果处理顶点颜色时出错，记录警告但继续
                    print(f"Warning: Failed to process vertex_colors for geometry '{name}': {e}")
                    vertex_colors = None
                
                # 关键修复：如果只有面颜色而没有顶点颜色，需要从面颜色推导顶点颜色
                # 这是因为 process() 中的 merge_vertices 会调用 visual.update_vertices(mask)
                # 如果只有面颜色，update_vertices 会出错
                if face_colors is not None and vertex_colors is None:
                    # 从面颜色推导顶点颜色：每个顶点取所有包含该顶点的面的颜色的平均值
                    vertex_colors = np.zeros((actual_num_vertices, 4), dtype=np.float32)
                    vertex_counts = np.zeros(actual_num_vertices, dtype=np.int32)
                    
                    # 使用 temp_mesh.faces（已经 process 过）来确保索引正确
                    for face_idx, face in enumerate(temp_mesh.faces):
                        face_color = face_colors[face_idx].astype(np.float32)
                        for vertex_idx in face:
                            if 0 <= vertex_idx < actual_num_vertices:
                                vertex_colors[vertex_idx] += face_color
                                vertex_counts[vertex_idx] += 1
                    
                    # 计算平均值
                    valid_vertices = vertex_counts > 0
                    vertex_colors[valid_vertices] /= vertex_counts[valid_vertices, None]
                    # 对于没有面的顶点，使用白色
                    vertex_colors[~valid_vertices] = [255, 255, 255, 255]
                    
                    # 转换为 uint8
                    vertex_colors = np.clip(vertex_colors, 0, 255).astype(np.uint8)
                    fixed_visual.vertex_colors = vertex_colors
            
            # 使用修复后的 visual 创建最终的 Trimesh
            # 注意：这里使用 temp_mesh 的 vertices 和 faces（已经 process 过），避免重复 process
            tmesh = Trimesh(vertices=temp_mesh.vertices, faces=temp_mesh.faces, visual=fixed_visual, process=False)
            data.append(tmesh)
        
        mesh = trimesh.util.concatenate(data)
        # 注意：concatenate 后再次创建 Trimesh 时，process 可能会再次改变面数量
        # 所以我们需要再次修复 visual 信息
        mesh = Trimesh(vertices=mesh.vertices, faces=mesh.faces, visual=mesh.visual, process=process)
        
        # 关键修复：确保 visual 信息正确
        # 如果 process=True 导致面数量变化，需要修复面颜色
        if hasattr(mesh.visual, 'face_colors') and mesh.visual.face_colors is not None:
            num_faces = len(mesh.faces)
            face_colors = mesh.visual.face_colors
            if len(face_colors) != num_faces:
                print(f"Warning: scene2mesh - Face colors count ({len(face_colors)}) doesn't match faces count ({num_faces}). Fixing...")
                if len(face_colors) > num_faces:
                    # 截断
                    face_colors = face_colors[:num_faces]
                else:
                    # 填充（使用最后一个颜色或白色）
                    last_color = face_colors[-1:] if len(face_colors) > 0 else np.array([[255, 255, 255, 255]], dtype=np.uint8)
                    face_colors = np.vstack([face_colors, np.tile(last_color, (num_faces - len(face_colors), 1))])
                mesh.visual.face_colors = face_colors
        
        # 确保 vertex_colors 也正确（如果存在）
        if hasattr(mesh.visual, 'vertex_colors') and mesh.visual.vertex_colors is not None:
            num_vertices = len(mesh.vertices)
            vertex_colors = mesh.visual.vertex_colors
            if len(vertex_colors) != num_vertices:
                print(f"Warning: scene2mesh - Vertex colors count ({len(vertex_colors)}) doesn't match vertices count ({num_vertices}). Fixing...")
                if len(vertex_colors) > num_vertices:
                    # 截断
                    vertex_colors = vertex_colors[:num_vertices]
                else:
                    # 填充（使用最后一个颜色或白色）
                    last_color = vertex_colors[-1:] if len(vertex_colors) > 0 else np.array([[255, 255, 255, 255]], dtype=np.uint8)
                    vertex_colors = np.vstack([vertex_colors, np.tile(last_color, (num_vertices - len(vertex_colors), 1))])
                mesh.visual.vertex_colors = vertex_colors
    return mesh


def read_mesh(filename: Path, norm=False, process=True) -> Trimesh | None:
    """
    Read/convert a possible scene to mesh. 
    
    If conversion occurs, the returned mesh has only vertex and face data i.e. no texture information.

    NOTE: sometimes process=True does unexpected actions, such as cause face color misalignment with faces
    """    
    source = trimesh.load(filename)

    if isinstance(source, trimesh.Scene):
        mesh = scene2mesh(source, process=process)
    else:
        assert(isinstance(source, trimesh.Trimesh))
        mesh = source
    if norm:
        mesh = norm_mesh(mesh)
    return mesh


def read_scene(filename: Path, norm=False) -> Scene | None:
    """
    读取场景或网格文件，返回 Scene 对象（保留纹理信息）
    如果加载的是 Trimesh，会转换为 Scene
    """
    source = trimesh.load(filename)
    
    # 如果加载的是 Trimesh 而不是 Scene，需要转换为 Scene
    if isinstance(source, trimesh.Trimesh):
        # 创建一个新的 Scene 并添加 mesh
        scene = trimesh.Scene()
        scene.add_geometry(source)
        source = scene
    
    # 确保是 Scene 对象
    if not isinstance(source, trimesh.Scene):
        raise ValueError(f"Expected Scene or Trimesh, got {type(source)}")
    
    source = scene2scene_no_transform(source)
    if norm:
        source = norm_scene(source)
    return source


if __name__ == '__main__':
    mesh = read_mesh('/home/ubuntu/meshseg/tests/examples/0ba4ae3aa97b4298866a2903de4fd1e7.glb')
    print(mesh.faces.shape)
    print(mesh.vertices.shape)
