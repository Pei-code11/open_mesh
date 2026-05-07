import os
os.environ['PYOPENGL_PLATFORM'] = 'egl'
os.environ['EGL_DEVICE_ID'] = '-1' # NOTE: necessary to not create GPU contention

### START VOODOO ###
# Dark encantation for disabling anti-aliasing in pyrender (if needed)
import OpenGL.GL
antialias_active = False
old_gl_enable = OpenGL.GL.glEnable
def new_gl_enable(value):
    if not antialias_active and value == OpenGL.GL.GL_MULTISAMPLE:
        OpenGL.GL.glDisable(value)
    else:
        old_gl_enable(value)
OpenGL.GL.glEnable = new_gl_enable
import pyrender
### END VOODOO ###

import cv2
import numpy as np
import torch
from numpy.random import RandomState
from PIL import Image
from pyrender.shader_program import ShaderProgramCache as DefaultShaderCache
from trimesh import Trimesh, Scene
from omegaconf import OmegaConf
from tqdm import tqdm

from samesh.data.common import NumpyTensor
from samesh.data.loaders import scene2mesh
from samesh.utils.cameras import HomogeneousTransform, sample_view_matrices, sample_view_matrices_polyhedra
from samesh.utils.math import range_norm
from samesh.utils.mesh import duplicate_verts
from samesh.renderer.shader_programs import *


def colormap_faces(faces: NumpyTensor['h w'], background=np.array([255, 255, 255])) -> Image.Image:
    """
    Given a face id map, color each face with a random color.
    """
    #print(np.unique(faces, return_counts=True))
    palette = RandomState(0).randint(0, 255, (np.max(faces + 2), 3)) # must init every time to get same colors
    #print(palette)
    palette[0] = background
    image = palette[faces + 1, :].astype(np.uint8) # shift -1 to 0
    return Image.fromarray(image)


def colormap_norms(norms: NumpyTensor['h w'], background=np.array([255, 255, 255])) -> Image.Image:
    """
    Given a normal map, color each normal with a color.
    """
    norms = (norms + 1) / 2
    norms = (norms * 255).astype(np.uint8)
    return Image.fromarray(norms)


DEFAULT_CAMERA_PARAMS = {'fov': 60, 'znear': 0.01, 'zfar': 16}


class Renderer:
    """
    """
    def __init__(self, config: OmegaConf):
        """
        """
        self.config = config
        # 关键修复：添加错误处理和重试机制来创建 OffscreenRenderer
        # EGL 上下文可能被占用，需要重试
        max_retries = 3
        retry_delay = 0.5
        for attempt in range(max_retries):
            try:
                self.renderer = pyrender.OffscreenRenderer(*config.target_dim)
                break
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"Warning: Failed to create OffscreenRenderer (attempt {attempt + 1}/{max_retries}): {e}")
                    print(f"  Retrying in {retry_delay} seconds...")
                    import time
                    time.sleep(retry_delay)
                else:
                    print(f"Error: Failed to create OffscreenRenderer after {max_retries} attempts: {e}")
                    print("Possible solutions:")
                    print("1. Check if another process is using the GPU")
                    print("2. Try setting EGL_DEVICE_ID to a different value")
                    print("3. Restart the Python process")
                    raise
        self.shaders = {
            'default': DefaultShaderCache(),
            'normals': NormalShaderCache(),
            'faceids': FaceidShaderCache(),
            'barycnt': BarycentricShaderCache(),
        }

    def delete(self):
        """释放 OffscreenRenderer 占用的 OpenGL/EGL 资源和文件描述符，避免批量运行时 'Too many open files'。"""
        try:
            if hasattr(self, 'renderer') and self.renderer is not None:
                if hasattr(self.renderer, 'delete'):
                    self.renderer.delete()
                self.renderer = None
        except Exception as e:
            print(f"Warning: Renderer.delete() failed: {e}")

    def set_object(self, source: Trimesh | Scene, smooth=False, force_no_texture=False, convert_texture_to_colors=False):
        """
        加载场景或网格到渲染器
        force_no_texture: 如果为 True，强制移除纹理（用于避免 OpenGL 纹理加载问题）
        convert_texture_to_colors: 如果为 True，将纹理转换为顶点/面颜色（推荐，避免 OpenGL 问题）
        """
        # 如果要将纹理转换为颜色，先处理
        if convert_texture_to_colors:
            from samesh.data.loaders import texture_to_colors
            # 使用 'face' 颜色，因为 pyrender 的 default shader 对面颜色的支持更稳定
            # 面颜色直接对应每个面，不需要插值
            source = texture_to_colors(source, visual_kind='face')
        # 如果需要强制移除纹理，先处理
        elif force_no_texture:
            from samesh.data.loaders import remove_texture
            if isinstance(source, Scene):
                source = remove_texture(source, visual_kind='face')
            elif isinstance(source, Trimesh):
                source = remove_texture(source, visual_kind='face')
        
        if isinstance(source, Scene):
            self.tmesh = scene2mesh(source)
            # 关键修复：scene2mesh 可能会移除重复顶点，导致顶点数量变化
            # 如果原始几何体有面颜色，需要根据合并后的网格重新生成顶点颜色
            if hasattr(self.tmesh.visual, 'face_colors') and self.tmesh.visual.face_colors is not None:
                print(f"Debug: After scene2mesh - vertices: {len(self.tmesh.vertices)}, faces: {len(self.tmesh.faces)}, face_colors: {len(self.tmesh.visual.face_colors)}")
                # 从面颜色重新生成顶点颜色（因为顶点数量可能已经改变）
                face_colors = self.tmesh.visual.face_colors
                num_vertices = len(self.tmesh.vertices)
                num_faces = len(self.tmesh.faces)
                
                # 确保面颜色数量匹配面数量
                if len(face_colors) != num_faces:
                    print(f"Warning: Face colors count ({len(face_colors)}) doesn't match faces count ({num_faces}). Adjusting...")
                    if len(face_colors) > num_faces:
                        face_colors = face_colors[:num_faces]
                    else:
                        # 填充
                        last_color = face_colors[-1:] if len(face_colors) > 0 else np.array([[255, 255, 255, 255]], dtype=np.uint8)
                        face_colors = np.vstack([face_colors, np.tile(last_color, (num_faces - len(face_colors), 1))])
                    self.tmesh.visual.face_colors = face_colors
                
                # 将面颜色转换为顶点颜色（每个顶点取所有包含该顶点的面的颜色的平均值）
                vertex_colors = np.zeros((num_vertices, 4), dtype=np.float32)
                vertex_counts = np.zeros(num_vertices, dtype=np.int32)
                
                for face_idx, face in enumerate(self.tmesh.faces):
                    face_color = face_colors[face_idx].astype(np.float32)
                    for vertex_idx in face:
                        if 0 <= vertex_idx < num_vertices:
                            vertex_colors[vertex_idx] += face_color
                            vertex_counts[vertex_idx] += 1
                
                # 计算平均值
                valid_vertices = vertex_counts > 0
                vertex_colors[valid_vertices] /= vertex_counts[valid_vertices, None]
                # 对于没有面的顶点，使用白色
                vertex_colors[~valid_vertices] = [255, 255, 255, 255]
                
                # 转换为 uint8
                vertex_colors = np.clip(vertex_colors, 0, 255).astype(np.uint8)
                self.tmesh.visual.vertex_colors = vertex_colors
                print(f"Debug: Regenerated {len(vertex_colors)} vertex colors from {len(face_colors)} face colors after scene2mesh")
            
            # 关键修复：先清理场景，避免 OpenGL VAO 冲突
            # 注意：不要每次都创建新的 Scene 对象，而是重用现有的场景对象
            # 这样可以避免 OpenGL 上下文冲突
            if hasattr(self, 'scene') and self.scene is not None:
                # 移除所有节点，但保留场景对象
                for node in list(self.scene.nodes):
                    self.scene.remove_node(node)
            else:
                # 只有在场景不存在时才创建新场景
                # 关键修复：使用环境光强度1.0，确保顶点颜色正确显示
                # 如果使用纹理/顶点颜色，需要足够的环境光来显示颜色
                self.scene = pyrender.Scene(ambient_light=[1.0, 1.0, 1.0]) # RGB no direction
            for name, geom in source.geometry.items():
                if name in source.graph:
                    pose, _ = source.graph[name]
                else:
                    pose = None
                
                # 关键修复：无论 convert_texture_to_colors 是否为 True，都要检查并转换面颜色
                # 因为 scene 可能已经在之前被转换过了，但我们需要确保顶点颜色正确设置
                
                # 调试：检查面颜色是否正确设置
                # 关键修复：在访问 vertex_colors 之前，先检查 face_colors 的形状
                if hasattr(geom.visual, 'face_colors') and geom.visual.face_colors is not None:
                    fc = geom.visual.face_colors
                    num_faces_check = len(geom.faces)
                    print(f"Debug: Geometry '{name}' has face_colors: shape={fc.shape}, dtype={fc.dtype}, min={fc.min()}, max={fc.max()}, mean={fc.mean():.2f}, faces={num_faces_check}")
                    if len(fc) != num_faces_check:
                        print(f"Warning: Geometry '{name}' face_colors count ({len(fc)}) doesn't match faces count ({num_faces_check})!")
                # 安全地检查 vertex_colors（使用 try-except 避免形状检查错误）
                try:
                    if hasattr(geom.visual, 'vertex_colors'):
                        vc = geom.visual.vertex_colors
                        if vc is not None and len(vc) > 0:
                            print(f"Debug: Geometry '{name}' has vertex_colors: shape={vc.shape}, dtype={vc.dtype}, min={vc.min()}, max={vc.max()}, mean={vc.mean():.2f}")
                        else:
                            if not (hasattr(geom.visual, 'face_colors') and geom.visual.face_colors is not None):
                                print(f"Warning: Geometry '{name}' has no face_colors or vertex_colors!")
                except ValueError as e:
                    # face_colors 形状不正确，无法访问 vertex_colors
                    if "face colors incorrect shape" in str(e).lower():
                        if hasattr(geom.visual, 'face_colors') and geom.visual.face_colors is not None:
                            print(f"Warning: Geometry '{name}' has face_colors but cannot access vertex_colors due to shape mismatch. Will fix later.")
                        else:
                            print(f"Warning: Geometry '{name}' has no face_colors or vertex_colors!")
                    else:
                        raise
                
                # 关键修复：在传递给 pyrender 之前，再次验证面的索引
                num_vertices = len(geom.vertices)
                if len(geom.faces) > 0:
                    max_face_idx = geom.faces.max()
                    min_face_idx = geom.faces.min()
                    if max_face_idx >= num_vertices or min_face_idx < 0:
                        print(f"Warning: Geometry '{name}' has face indices out of range (min: {min_face_idx}, max: {max_face_idx}, vertices: {num_vertices}). Fixing...")
                        # 裁剪面的索引
                        geom.faces = np.clip(geom.faces, 0, num_vertices - 1)
                        # 如果仍有问题，移除无效面
                        if geom.faces.max() >= num_vertices:
                            valid_mask = (geom.faces < num_vertices).all(axis=1) & (geom.faces >= 0).all(axis=1)
                            num_invalid = np.sum(~valid_mask)
                            if num_invalid > 0:
                                print(f"Removing {num_invalid} invalid faces from geometry '{name}'...")
                                geom.faces = geom.faces[valid_mask]
                                # 如果使用面颜色，也需要更新面颜色
                                if hasattr(geom.visual, 'face_colors') and geom.visual.face_colors is not None:
                                    if len(geom.visual.face_colors) == len(valid_mask):
                                        # face_colors 数量与原始 faces 数量匹配，使用 mask 过滤
                                        geom.visual.face_colors = geom.visual.face_colors[valid_mask]
                                    elif len(geom.visual.face_colors) > len(geom.faces):
                                        # face_colors 数量大于新的 faces 数量，截断
                                        geom.visual.face_colors = geom.visual.face_colors[:len(geom.faces)]
                                    # 如果 face_colors 数量小于 faces 数量，会在后面填充
                
                # 关键修复：如果只有面颜色，需要转换为顶点颜色（因为 pyrender 的 default shader 使用顶点颜色）
                # 面颜色需要插值到顶点上
                # 注意：无论 convert_texture_to_colors 是否为 True，都要执行这个转换
                if hasattr(geom.visual, 'face_colors') and geom.visual.face_colors is not None:
                    # 关键修复：在访问 vertex_colors 之前，先确保 face_colors 的形状正确
                    # 因为 trimesh 在访问 vertex_colors 时会检查 face_colors 的形状
                    face_colors = geom.visual.face_colors
                    num_faces_geom = len(geom.faces)
                    
                    # 确保 face_colors 的数量与 faces 的数量匹配
                    if len(face_colors) != num_faces_geom:
                        print(f"Warning: Geometry '{name}' face_colors count ({len(face_colors)}) doesn't match faces count ({num_faces_geom}). Fixing...")
                        if len(face_colors) > num_faces_geom:
                            # 截断
                            face_colors = face_colors[:num_faces_geom]
                        else:
                            # 填充
                            last_color = face_colors[-1:] if len(face_colors) > 0 else np.array([[255, 255, 255, 255]], dtype=np.uint8)
                            face_colors = np.vstack([face_colors, np.tile(last_color, (num_faces_geom - len(face_colors), 1))])
                        # 更新 geom.visual.face_colors
                        geom.visual.face_colors = face_colors
                    
                    # 现在可以安全地检查 vertex_colors
                    has_vertex_colors = False
                    try:
                        # 尝试访问 vertex_colors（可能会因为 face_colors 形状问题而失败）
                        if hasattr(geom.visual, 'vertex_colors'):
                            vc = geom.visual.vertex_colors
                            if vc is not None and len(vc) > 0:
                                has_vertex_colors = True
                    except ValueError as e:
                        # face_colors 形状仍然不正确，无法访问 vertex_colors
                        if "face colors incorrect shape" in str(e).lower():
                            print(f"Warning: Cannot access vertex_colors for geometry '{name}' due to face_colors shape issue. Will convert from face_colors.")
                            has_vertex_colors = False
                        else:
                            raise
                    
                    if not has_vertex_colors:
                        # 只有面颜色，需要转换为顶点颜色
                        print(f"Debug: Converting face_colors to vertex_colors for pyrender compatibility...")
                        face_colors = geom.visual.face_colors
                        # 确保面颜色是 RGBA 格式
                        if face_colors.shape[1] == 3:
                            alpha = np.ones((len(face_colors), 1), dtype=np.uint8) * 255
                            face_colors = np.concatenate([face_colors, alpha], axis=1)
                        
                        # 将面颜色分配给顶点：每个顶点取所有包含该顶点的面的颜色的平均值
                        vertex_colors = np.zeros((num_vertices, 4), dtype=np.float32)
                        vertex_counts = np.zeros(num_vertices, dtype=np.int32)
                        
                        for face_idx, face in enumerate(geom.faces):
                            face_color = face_colors[face_idx].astype(np.float32)
                            for vertex_idx in face:
                                if 0 <= vertex_idx < num_vertices:
                                    vertex_colors[vertex_idx] += face_color
                                    vertex_counts[vertex_idx] += 1
                        
                        # 计算平均值
                        valid_vertices = vertex_counts > 0
                        vertex_colors[valid_vertices] /= vertex_counts[valid_vertices, None]
                        # 对于没有面的顶点，使用白色
                        vertex_colors[~valid_vertices] = [255, 255, 255, 255]
                        
                        # 转换为 uint8
                        vertex_colors = np.clip(vertex_colors, 0, 255).astype(np.uint8)
                        geom.visual.vertex_colors = vertex_colors
                        print(f"Debug: Converted {len(face_colors)} face colors to {len(vertex_colors)} vertex colors")
                        print(f"Debug: Vertex colors stats - min={vertex_colors.min()}, max={vertex_colors.max()}, mean={vertex_colors.mean():.2f}")
                
                # 如果使用顶点颜色，确保顶点颜色数量匹配
                if hasattr(geom.visual, 'vertex_colors') and geom.visual.vertex_colors is not None:
                    vc_count = len(geom.visual.vertex_colors)
                    if vc_count != num_vertices:
                        print(f"Warning: Geometry '{name}' vertex colors count ({vc_count}) doesn't match vertices count ({num_vertices}). Adjusting...")
                        if vc_count < num_vertices:
                            # 填充
                            last_color = geom.visual.vertex_colors[-1:] if vc_count > 0 else np.array([[255, 255, 255, 255]], dtype=np.uint8)
                            geom.visual.vertex_colors = np.vstack([geom.visual.vertex_colors, np.tile(last_color, (num_vertices - vc_count, 1))])
                            # 更新 vc_count
                            vc_count = len(geom.visual.vertex_colors)
                        else:
                            # 截断顶点颜色之前，必须先修复面的索引
                            # 因为面的索引可能指向超出截断后范围的顶点
                            if len(geom.faces) > 0:
                                max_face_idx = geom.faces.max()
                                if max_face_idx >= num_vertices:
                                    print(f"Warning: Face indices (max: {max_face_idx}) exceed vertex count ({num_vertices}) before truncating vertex colors. Fixing faces first...")
                                    # 裁剪面的索引到有效范围
                                    geom.faces = np.clip(geom.faces, 0, num_vertices - 1)
                                    # 如果仍有问题，移除无效面
                                    if geom.faces.max() >= num_vertices:
                                        valid_mask = (geom.faces < num_vertices).all(axis=1) & (geom.faces >= 0).all(axis=1)
                                        num_invalid = np.sum(~valid_mask)
                                        if num_invalid > 0:
                                            print(f"Removing {num_invalid} invalid faces before truncating vertex colors...")
                                            geom.faces = geom.faces[valid_mask]
                            # 现在可以安全地截断顶点颜色
                            geom.visual.vertex_colors = geom.visual.vertex_colors[:num_vertices]
                            vc_count = num_vertices
                
                # 最终验证：确保面的索引在顶点颜色数组范围内
                if hasattr(geom.visual, 'vertex_colors') and geom.visual.vertex_colors is not None:
                    vc_count = len(geom.visual.vertex_colors)
                    if len(geom.faces) > 0:
                        max_face_idx = geom.faces.max()
                        min_face_idx = geom.faces.min()
                        if max_face_idx >= vc_count or min_face_idx < 0:
                            print(f"CRITICAL: Geometry '{name}' face indices (min: {min_face_idx}, max: {max_face_idx}) out of vertex colors range [0, {vc_count-1}]. Final fix...")
                            # 最终修复：裁剪面的索引
                            geom.faces = np.clip(geom.faces, 0, vc_count - 1)
                            # 如果仍有问题，移除无效面
                            if geom.faces.max() >= vc_count:
                                valid_mask = (geom.faces < vc_count).all(axis=1) & (geom.faces >= 0).all(axis=1)
                                num_invalid = np.sum(~valid_mask)
                                if num_invalid > 0:
                                    print(f"Removing {num_invalid} invalid faces as final fix...")
                                    geom.faces = geom.faces[valid_mask]
                
                # 如果已经转换了纹理为颜色，直接加载（不会有纹理问题）
                if convert_texture_to_colors or force_no_texture:
                    mesh = pyrender.Mesh.from_trimesh(geom, smooth=smooth)
                else:
                    # 尝试加载，如果失败则移除纹理
                    try:
                        mesh = pyrender.Mesh.from_trimesh(geom, smooth=smooth)
                    except Exception as e:
                        # 如果纹理加载失败，尝试移除纹理后添加
                        print(f"Warning: Failed to load mesh with texture for {name}: {e}")
                        print("Attempting to load without texture...")
                        from samesh.data.loaders import remove_texture
                        geom_no_texture = remove_texture(geom.copy(), visual_kind='face')
                        try:
                            mesh = pyrender.Mesh.from_trimesh(geom_no_texture, smooth=smooth)
                        except Exception as e2:
                            print(f"Error: Failed to load mesh even without texture: {e2}")
                            raise
                
                # 关键修复：确保材质不会覆盖顶点颜色
                # pyrender 的 default shader 需要材质使用顶点颜色，而不是 baseColorFactor
                if hasattr(mesh, 'primitives') and len(mesh.primitives) > 0:
                    for prim in mesh.primitives:
                        # 检查是否有顶点颜色
                        if hasattr(prim, 'color_0') and prim.color_0 is not None:
                            color_data = prim.color_0
                            print(f"Debug: Mesh primitive has color_0: shape={color_data.shape}, dtype={color_data.dtype}, min={color_data.min()}, max={color_data.max()}, mean={color_data.mean():.3f}")
                            # 检查是否有非白色颜色（RGB 不全为 1.0）
                            non_white_mask = (color_data[:, :3] < 0.99).any(axis=1)
                            num_non_white = np.sum(non_white_mask)
                            print(f"Debug: {num_non_white}/{len(color_data)} vertices have non-white colors (RGB < 0.99)")
                            if num_non_white > 0:
                                non_white_colors = color_data[non_white_mask]
                                print(f"Debug: Non-white color sample (first 5): {non_white_colors[:5, :3]}")
                            
                            # 关键修复：确保材质使用顶点颜色
                            # 如果材质有 baseColorFactor，将其设置为 [1,1,1,1]，让顶点颜色生效
                            if hasattr(prim, 'material') and prim.material is not None:
                                # 检查材质类型（使用字符串检查，避免导入问题）
                                material_type = type(prim.material).__name__
                                if 'MetallicRoughness' in material_type or hasattr(prim.material, 'baseColorFactor'):
                                    # 设置 baseColorFactor 为白色 [1,1,1,1]，让顶点颜色生效
                                    # 注意：pyrender 的 default shader 需要 baseColorFactor = [1,1,1,1] 才能使用顶点颜色
                                    old_base_color = getattr(prim.material, 'baseColorFactor', None)
                                    print(f"Debug: Material baseColorFactor before: {old_base_color}")
                                    prim.material.baseColorFactor = [1.0, 1.0, 1.0, 1.0]
                                    # 关键修复：禁用金属度和粗糙度，确保顶点颜色直接显示
                                    if hasattr(prim.material, 'metallicFactor'):
                                        prim.material.metallicFactor = 0.0
                                    if hasattr(prim.material, 'roughnessFactor'):
                                        prim.material.roughnessFactor = 1.0
                                    print(f"Debug: Set material baseColorFactor to [1,1,1,1], metallicFactor=0.0, roughnessFactor=1.0 to use vertex colors")
                        else:
                            print(f"Warning: Mesh primitive has no color_0 attribute!")
                self.scene.add(mesh, pose=pose)
        
        elif isinstance(source, Trimesh):
            self.tmesh = source
            # 关键修复：先清理场景，避免 OpenGL VAO 冲突
            if hasattr(self, 'scene') and self.scene is not None:
                # 移除所有节点
                for node in list(self.scene.nodes):
                    self.scene.remove_node(node)
            self.scene = pyrender.Scene(ambient_light=[1.0, 1.0, 1.0])
            
            # 关键修复：无论 convert_texture_to_colors 是否为 True，都要检查并转换面颜色
            num_vertices = len(source.vertices)
            num_faces = len(source.faces)
            
            # 如果只有面颜色，需要转换为顶点颜色（因为 pyrender 的 default shader 使用顶点颜色）
            if hasattr(source.visual, 'face_colors') and source.visual.face_colors is not None:
                face_colors = source.visual.face_colors
                # 关键修复：验证面颜色形状是否正确
                # trimesh 要求面颜色的数量必须与面的数量匹配
                if face_colors.shape[0] != num_faces:
                    print(f"Debug: Warning - face_colors shape mismatch: {face_colors.shape[0]} colors but {num_faces} faces. Clearing face_colors.")
                    # 清除形状不匹配的面颜色
                    source.visual.face_colors = None
                    face_colors = None
                
                # 安全地检查 vertex_colors：访问该属性可能触发 trimesh 内部对 face_colors 形状的校验并抛出 ValueError
                has_vertex_colors = False
                if face_colors is not None:
                    try:
                        if hasattr(source.visual, 'vertex_colors') and source.visual.vertex_colors is not None:
                            has_vertex_colors = True
                    except (ValueError, AttributeError):
                        # face colors incorrect shape 等校验失败时，视为无有效 vertex_colors，需从 face_colors 转换
                        has_vertex_colors = False
                
                # 只有在面颜色存在且无有效顶点颜色时才尝试从 face 转为 vertex
                if face_colors is not None and not has_vertex_colors:
                    # 只有面颜色，需要转换为顶点颜色
                    print(f"Debug: Converting Trimesh face_colors to vertex_colors for pyrender compatibility...")
                    # 确保面颜色是 RGBA 格式
                    if face_colors.shape[1] == 3:
                        alpha = np.ones((len(face_colors), 1), dtype=np.uint8) * 255
                        face_colors = np.concatenate([face_colors, alpha], axis=1)
                    
                    # 将面颜色分配给顶点：每个顶点取所有包含该顶点的面的颜色的平均值
                    vertex_colors = np.zeros((num_vertices, 4), dtype=np.float32)
                    vertex_counts = np.zeros(num_vertices, dtype=np.int32)
                    
                    for face_idx, face in enumerate(source.faces):
                        face_color = face_colors[face_idx].astype(np.float32)
                        for vertex_idx in face:
                            if 0 <= vertex_idx < num_vertices:
                                vertex_colors[vertex_idx] += face_color
                                vertex_counts[vertex_idx] += 1
                    
                    # 计算平均值
                    valid_vertices = vertex_counts > 0
                    vertex_colors[valid_vertices] /= vertex_counts[valid_vertices, None]
                    # 对于没有面的顶点，使用白色
                    vertex_colors[~valid_vertices] = [255, 255, 255, 255]
                    
                    # 转换为 uint8
                    vertex_colors = np.clip(vertex_colors, 0, 255).astype(np.uint8)
                    source.visual.vertex_colors = vertex_colors
                    print(f"Debug: Converted {len(face_colors)} face colors to {len(vertex_colors)} vertex colors for Trimesh")
                    print(f"Debug: Vertex colors stats - min={vertex_colors.min()}, max={vertex_colors.max()}, mean={vertex_colors.mean():.2f}")
            
            # 如果已经转换了纹理为颜色，直接加载（不会有纹理问题）
            # 关键修复：使用 smooth=False 来确保顶点颜色正确显示（flat shading）
            if convert_texture_to_colors or force_no_texture:
                # 对于纹理/顶点颜色，使用 flat shading (smooth=False) 来确保颜色正确显示
                mesh = pyrender.Mesh.from_trimesh(source, smooth=False)
            else:
                # 尝试加载，如果失败则移除纹理
                try:
                    mesh = pyrender.Mesh.from_trimesh(source, smooth=smooth)
                except Exception as e:
                    # 如果纹理加载失败，尝试移除纹理后添加
                    print(f"Warning: Failed to load mesh with texture: {e}")
                    print("Attempting to load without texture...")
                    from samesh.data.loaders import remove_texture
                    source_no_texture = remove_texture(source.copy(), visual_kind='face')
                    try:
                        mesh = pyrender.Mesh.from_trimesh(source_no_texture, smooth=smooth)
                    except Exception as e2:
                        print(f"Error: Failed to load mesh even without texture: {e2}")
                        raise
            
            # 关键修复：确保材质不会覆盖顶点颜色
            # pyrender 的 default shader 需要材质使用顶点颜色，而不是 baseColorFactor
            if hasattr(mesh, 'primitives') and len(mesh.primitives) > 0:
                for prim in mesh.primitives:
                    # 检查是否有顶点颜色
                    if hasattr(prim, 'color_0') and prim.color_0 is not None:
                        color_data = prim.color_0
                        print(f"Debug: Trimesh primitive has color_0: shape={color_data.shape}, dtype={color_data.dtype}, min={color_data.min()}, max={color_data.max()}, mean={color_data.mean():.3f}")
                        # 检查是否有非白色颜色（RGB 不全为 1.0）
                        non_white_mask = (color_data[:, :3] < 0.99).any(axis=1)
                        num_non_white = np.sum(non_white_mask)
                        print(f"Debug: {num_non_white}/{len(color_data)} vertices have non-white colors (RGB < 0.99)")
                        if num_non_white > 0:
                            non_white_colors = color_data[non_white_mask]
                            print(f"Debug: Non-white color sample (first 5): {non_white_colors[:5, :3]}")
                        
                        # 关键修复：确保材质使用顶点颜色
                        # 如果材质有 baseColorFactor，将其设置为 [1,1,1,1]，让顶点颜色生效
                        if hasattr(prim, 'material') and prim.material is not None:
                            # 检查材质类型（使用字符串检查，避免导入问题）
                            material_type = type(prim.material).__name__
                            if 'MetallicRoughness' in material_type or hasattr(prim.material, 'baseColorFactor'):
                                # 设置 baseColorFactor 为白色 [1,1,1,1]，让顶点颜色生效
                                # 注意：pyrender 的 default shader 需要 baseColorFactor = [1,1,1,1] 才能使用顶点颜色
                                old_base_color = getattr(prim.material, 'baseColorFactor', None)
                                print(f"Debug: Trimesh material baseColorFactor before: {old_base_color}")
                                prim.material.baseColorFactor = [1.0, 1.0, 1.0, 1.0]
                                # 关键修复：禁用金属度和粗糙度，确保顶点颜色直接显示
                                if hasattr(prim.material, 'metallicFactor'):
                                    prim.material.metallicFactor = 0.0
                                if hasattr(prim.material, 'roughnessFactor'):
                                    prim.material.roughnessFactor = 1.0
                                print(f"Debug: Set Trimesh material baseColorFactor to [1,1,1,1], metallicFactor=0.0, roughnessFactor=1.0 to use vertex colors")
                    else:
                        print(f"Warning: Trimesh primitive has no color_0 attribute!")
            
            self.scene.add(mesh)

        else:
            raise ValueError(f'Invalid source type {type(source)}')
        
        # rearrange mesh for faceid rendering
        # 关键：duplicate_verts 会复制顶点，但面的数量保持不变
        # duplicate_verts 后的面索引是 [0, 1, 2, ..., len(self.tmesh.faces)-1]
        # 这些索引直接对应 self.tmesh 的面索引，所以可以直接用于 lift
        self.tmesh_faceid = duplicate_verts(self.tmesh)
        
        # 验证：确保面索引对应关系正确
        if len(self.tmesh_faceid.faces) != len(self.tmesh.faces):
            raise ValueError(f"Face count mismatch: tmesh_faceid has {len(self.tmesh_faceid.faces)} faces, but tmesh has {len(self.tmesh.faces)} faces")
        
        # 关键修复：先清理 faceid 场景，避免 OpenGL VAO 冲突
        # 注意：不要每次都创建新的 Scene 对象，而是重用现有的场景对象
        # 这样可以避免 OpenGL 上下文冲突
        if hasattr(self, 'scene_faceid') and self.scene_faceid is not None:
            # 移除所有节点，但保留场景对象
            for node in list(self.scene_faceid.nodes):
                self.scene_faceid.remove_node(node)
        else:
            # 只有在场景不存在时才创建新场景
            self.scene_faceid = pyrender.Scene(ambient_light=[1.0, 1.0, 1.0])
        
        # 无论场景是新建的还是重用的，都要添加 mesh
        self.scene_faceid.add(
            pyrender.Mesh.from_trimesh(self.tmesh_faceid, smooth=smooth)
        )
        
        # 调试信息：验证面索引对应关系
        print(f"Debug: Face index mapping - tmesh has {len(self.tmesh.faces)} faces, tmesh_faceid has {len(self.tmesh_faceid.faces)} faces")
        print(f"Debug: Face indices in tmesh_faceid should be [0, 1, 2, ..., {len(self.tmesh_faceid.faces)-1}]")

    def set_camera(self, camera_params: dict = None):
        """
        """
        self.camera_params = camera_params or dict(DEFAULT_CAMERA_PARAMS)
        self.camera_params['yfov'] = self.camera_params.get('yfov', self.camera_params.pop('fov'))
        self.camera_params['yfov'] = self.camera_params['yfov'] * np.pi / 180.0
        self.camera = pyrender.PerspectiveCamera(**self.camera_params)
        
        self.camera_node        = self.scene       .add(self.camera)
        self.camera_node_faceid = self.scene_faceid.add(self.camera)
        
    def render(
        self, 
        pose: HomogeneousTransform, 
        lightdir=np.array([0.0, 0.0, 1.0]), uv_map=False, interpolate_norms=True, blur_matte=False
    ) -> dict:
        """
        """
        self.scene       .set_pose(self.camera_node       , pose)
        self.scene_faceid.set_pose(self.camera_node_faceid, pose)

        def render(shader: str, scene):
            """
            """
            self.renderer._renderer._program_cache = self.shaders[shader]
            # 关键修复：添加错误处理和重试机制来处理 EGL 上下文错误
            max_retries = 3
            retry_delay = 0.1
            for attempt in range(max_retries):
                try:
                    return self.renderer.render(scene)
                except Exception as e:
                    error_str = str(e)
                    # 检查是否是 EGL 上下文错误
                    if "GLError" in error_str or "eglMakeCurrent" in error_str or "12296" in error_str:
                        if attempt < max_retries - 1:
                            print(f"Warning: EGL context error during render (attempt {attempt + 1}/{max_retries}): {e}")
                            print(f"  Retrying in {retry_delay} seconds...")
                            import time
                            time.sleep(retry_delay)
                            # 尝试重新创建渲染器上下文
                            try:
                                # 必须先 delete 旧 OffscreenRenderer 再创建新的，否则会泄漏 FD（Too many open files）
                                if self.renderer is not None and hasattr(self.renderer, 'delete'):
                                    try:
                                        self.renderer.delete()
                                    except Exception:
                                        pass
                                    self.renderer = None
                                # 重新创建渲染器
                                import pyrender as pyrender_module
                                self.renderer = pyrender_module.OffscreenRenderer(*self.config.target_dim)
                                # 重新设置 shader cache
                                self.renderer._renderer._program_cache = self.shaders[shader]
                            except Exception as e2:
                                print(f"Warning: Failed to recreate renderer: {e2}")
                        else:
                            print(f"Error: EGL context error persists after {max_retries} attempts: {e}")
                            print("Possible solutions:")
                            print("1. Check if another process is using the GPU")
                            print("2. Try setting EGL_DEVICE_ID to a different value")
                            print("3. Restart the Python process")
                            print("4. Try clearing GPU cache before rendering")
                            raise
                    else:
                        # 其他错误直接抛出
                        raise
        
        if uv_map:
            # 关键修复：为了正确显示顶点颜色，需要移除所有方向光，只使用环境光
            # pyrender的default shader使用PBR材质，方向光会影响最终颜色
            # 移除所有方向光，只保留环境光（已经在Scene创建时设置为[1.0, 1.0, 1.0]）
            # 这样顶点颜色可以直接显示，不会被光照方向影响
            import pyrender
            # 保存并移除所有方向光节点
            directional_light_nodes = []
            for node in list(self.scene.nodes):
                # 检查节点是否是方向光
                if hasattr(node, 'light') and isinstance(node.light, pyrender.DirectionalLight):
                    directional_light_nodes.append(node)
                    self.scene.remove_node(node)
            
            # 关键修复：检查场景中是否有其他光源（如点光源、聚光灯等）
            # 这些光源也可能影响最终颜色
            other_light_nodes = []
            for node in list(self.scene.nodes):
                if hasattr(node, 'light'):
                    light_type = type(node.light).__name__
                    if 'Light' in light_type and 'Directional' not in light_type:
                        other_light_nodes.append(node)
                        self.scene.remove_node(node)
            
            if len(directional_light_nodes) > 0:
                print(f"Debug: Removed {len(directional_light_nodes)} directional light(s) for uv_map rendering")
            if len(other_light_nodes) > 0:
                print(f"Debug: Removed {len(other_light_nodes)} other light(s) for uv_map rendering")
            
            # 关键调试：检查场景中的所有节点和材质
            if not hasattr(self, '_scene_nodes_checked'):
                print(f"Debug: Scene nodes after removing lights: {len(list(self.scene.nodes))} nodes")
                for i, node in enumerate(self.scene.nodes):
                    node_type = type(node).__name__
                    if hasattr(node, 'light'):
                        light_type = type(node.light).__name__
                        print(f"Debug: Scene node {i}: {node_type}, light: {light_type}")
                    elif hasattr(node, 'mesh'):
                        mesh_info = f"mesh with {len(node.mesh.primitives)} primitives"
                        print(f"Debug: Scene node {i}: {node_type}, {mesh_info}")
                        # 检查mesh的材质和顶点颜色
                        if len(node.mesh.primitives) > 0:
                            for j, prim in enumerate(node.mesh.primitives[:3]):  # 只检查前3个
                                if hasattr(prim, 'material') and prim.material is not None:
                                    mat = prim.material
                                    base_color = getattr(mat, 'baseColorFactor', None)
                                    metallic = getattr(mat, 'metallicFactor', None)
                                    roughness = getattr(mat, 'roughnessFactor', None)
                                    print(f"Debug: Primitive {j} material: baseColorFactor={base_color}, metallicFactor={metallic}, roughnessFactor={roughness}")
                                # 检查顶点颜色
                                if hasattr(prim, 'color_0') and prim.color_0 is not None:
                                    color_data = prim.color_0
                                    print(f"Debug: Primitive {j} color_0: shape={color_data.shape}, dtype={color_data.dtype}, min={color_data.min():.3f}, max={color_data.max():.3f}, mean={color_data.mean():.3f}")
                                    # 检查是否有非灰色颜色
                                    if color_data.shape[1] >= 3:
                                        rgb_data = color_data[:, :3]
                                        non_gray_mask = (rgb_data[:, 0] != rgb_data[:, 1]) | (rgb_data[:, 1] != rgb_data[:, 2])
                                        if np.any(non_gray_mask):
                                            non_gray_colors = rgb_data[non_gray_mask]
                                            unique_non_gray = np.unique(non_gray_colors, axis=0)
                                            print(f"Debug: Primitive {j} has {len(unique_non_gray)} unique non-gray colors")
                                            if len(unique_non_gray) <= 10:
                                                print(f"Debug: Primitive {j} non-gray colors: {unique_non_gray}")
                                        else:
                                            print(f"Debug: Primitive {j} has NO non-gray colors (all RGB channels are same)")
                # 检查场景的环境光
                ambient_light = getattr(self.scene, 'ambient_light', None)
                print(f"Debug: Scene ambient_light: {ambient_light}")
                self._scene_nodes_checked = True
            
            # 确保环境光强度足够高（已经在Scene创建时设置为[1.0, 1.0, 1.0]）
            # 这样顶点颜色可以直接显示，不经过光照计算
            
            # 关键修复：在渲染前，再次确保场景的环境光设置正确
            # pyrender 的 default shader 在 PBR 模式下，环境光会影响最终颜色
            # 如果环境光太弱，顶点颜色会被"变灰"
            if hasattr(self.scene, 'ambient_light'):
                current_ambient = self.scene.ambient_light
                if current_ambient is None or (isinstance(current_ambient, (list, np.ndarray)) and np.sum(current_ambient) < 2.5):
                    print(f"Debug: Scene ambient_light is too weak ({current_ambient}), setting to [1.0, 1.0, 1.0]")
                    self.scene.ambient_light = np.array([1.0, 1.0, 1.0], dtype=np.float32)
            
            raw_color, raw_depth = render('default', self.scene)
            
            # 关键调试：检查 raw_color 在前景区域的颜色分布（只在第一个视图打印）
            if not hasattr(self, '_raw_color_foreground_checked'):
                if raw_color.ndim == 3 and raw_color.shape[2] >= 3:
                    colors_flat = raw_color[:, :, :3].reshape(-1, 3)
                    foreground_mask_flat = (raw_depth.reshape(-1) > 0)
                    foreground_colors_flat = colors_flat[foreground_mask_flat]
                    if len(foreground_colors_flat) > 0:
                        unique_foreground = np.unique(foreground_colors_flat, axis=0)
                        print(f"Debug: raw_color foreground unique RGB combinations: {len(unique_foreground)}")
                        if len(unique_foreground) <= 20:
                            print(f"Debug: raw_color foreground unique RGB values: {unique_foreground}")
                        else:
                            print(f"Debug: raw_color foreground unique RGB values (first 20): {unique_foreground[:20]}")
                        # 检查是否有非灰色颜色
                        non_gray_mask = (foreground_colors_flat[:, 0] != foreground_colors_flat[:, 1]) | (foreground_colors_flat[:, 1] != foreground_colors_flat[:, 2])
                        if np.any(non_gray_mask):
                            non_gray_colors = foreground_colors_flat[non_gray_mask]
                            unique_non_gray = np.unique(non_gray_colors, axis=0)
                            print(f"Debug: raw_color foreground has {len(unique_non_gray)} unique non-gray colors")
                            if len(unique_non_gray) <= 20:
                                print(f"Debug: raw_color foreground non-gray colors: {unique_non_gray}")
                            else:
                                print(f"Debug: raw_color foreground non-gray colors (first 20): {unique_non_gray[:20]}")
                        else:
                            print(f"Debug: raw_color foreground has NO non-gray colors (all RGB channels are same)")
                self._raw_color_foreground_checked = True
            
            # 注意：不需要恢复方向光，因为环境光已经足够显示顶点颜色
        raw_norms, raw_depth = render('normals', self.scene)
        raw_faces, raw_depth = render('faceids', self.scene_faceid)
        raw_bcent, raw_depth = render('barycnt', self.scene_faceid)

        def render_norms(norms: NumpyTensor['h w 3']) -> NumpyTensor['h w 3']:
            """
            """
            return np.clip((norms / 255.0 - 0.5) * 2, -1, 1)

        def render_depth(depth: NumpyTensor['h w'], offset=2.8, alpha=0.8) -> NumpyTensor['h w']:
            """
            """
            return np.where(depth > 0, alpha * (1.0 - range_norm(depth, offset=offset)), 1)

        def render_faces(faces: NumpyTensor['h w 3']) -> NumpyTensor['h w']:
            """
            """
            faces = faces.astype(np.int32)
            faces = faces[:, :, 0] * 65536 + faces[:, :, 1] * 256 + faces[:, :, 2]
            faces[faces == (256 ** 3 - 1)] = -1 # set background to -1
            return faces

        def render_bcent(bcent: NumpyTensor['h w 3']) -> NumpyTensor['h w 3']:
            """
            """
            return np.clip(bcent / 255.0, 0, 1)

        def render_matte(
            norms: NumpyTensor['h w 3'],
            depth: NumpyTensor['h w'],
            faces: NumpyTensor['h w'],
            bcent: NumpyTensor['h w 3'],
            alpha=0.5, beta=0.25, gaussian_kernel_width=5, gaussian_sigma=1,
        ) -> NumpyTensor['h w 3']:
            """
            白模 matte 生成（与 version8 一致）：matte = 255 * (diffuse * alpha + beta)，
            diffuse = N·L（法线与光向点积），背景区 depth<=0 置为白。
            """
            if interpolate_norms: # NOTE requires process=True
                verts_index = self.tmesh.faces[faces.reshape(-1)]    # (n, 3)
                verts_norms = self.tmesh.vertex_normals[verts_index] # (n, 3, 3)
                norms = np.sum(verts_norms * bcent.reshape(-1, 3, 1), axis=1)
                norms = norms.reshape(bcent.shape)

            diffuse = np.sum(norms * lightdir, axis=2)
            diffuse = np.clip(diffuse, -1, 1)
            matte = 255 * (diffuse[:, :, None] * alpha + beta)
            matte = np.where(depth[:, :, None] > 0, matte, 255)
            matte = np.clip(matte, 0, 255).astype(np.uint8)
            matte = np.repeat(matte, 3, axis=2)
            
            if blur_matte:
                matte = (faces == -1)[:, :, None] * matte + \
                        (faces != -1)[:, :, None] * cv2.GaussianBlur(matte, (gaussian_kernel_width, gaussian_kernel_width), gaussian_sigma)
            return matte 

        norms = render_norms(raw_norms)
        depth = render_depth(raw_depth)
        faces = render_faces(raw_faces)
        bcent = render_bcent(raw_bcent)
        
        if uv_map:
            # 处理 raw_color：确保格式正确
            # pyrender 的 'default' shader 返回的颜色可能是浮点数（0-1）或整数（0-255）
            # 添加详细的调试信息（只在第一个视图打印，避免日志过多）
            # 关键：每次渲染时都检查，因为场景状态可能不同
            if not hasattr(self, '_uv_map_debug_printed'):
                print(f"Debug: raw_color shape={raw_color.shape}, dtype={raw_color.dtype}, min={raw_color.min()}, max={raw_color.max()}, mean={raw_color.mean():.3f}")
            if raw_color.ndim == 3:
                print(f"Debug: raw_color channels: {raw_color.shape[2]}")
                # 检查每个通道的统计信息
                for c in range(min(3, raw_color.shape[2])):
                    channel_data = raw_color[:, :, c]
                    unique_vals = np.unique(channel_data)
                    print(f"Debug: raw_color channel {c}: min={channel_data.min():.3f}, max={channel_data.max():.3f}, mean={channel_data.mean():.3f}, unique_count={len(unique_vals)}")
                    if len(unique_vals) <= 20:
                        print(f"Debug: raw_color channel {c} unique values: {unique_vals}")
                    else:
                        print(f"Debug: raw_color channel {c} unique values (first 20): {unique_vals[:20]}")
                # 检查整个图像的唯一颜色组合
                if raw_color.shape[2] >= 3:
                    # 将RGB通道合并为颜色向量
                    colors_flat = raw_color[:, :, :3].reshape(-1, 3)
                    unique_colors = np.unique(colors_flat, axis=0)
                    print(f"Debug: raw_color unique RGB combinations: {len(unique_colors)}")
                    if len(unique_colors) <= 20:
                        print(f"Debug: raw_color unique RGB values: {unique_colors}")
                    else:
                        print(f"Debug: raw_color unique RGB values (first 20): {unique_colors[:20]}")
                    # 检查是否有非灰色（RGB值不完全相同）的颜色
                    non_gray_mask = (colors_flat[:, 0] != colors_flat[:, 1]) | (colors_flat[:, 1] != colors_flat[:, 2])
                    non_gray_colors = colors_flat[non_gray_mask]
                    if len(non_gray_colors) > 0:
                        unique_non_gray = np.unique(non_gray_colors, axis=0)
                        print(f"Debug: raw_color has {len(unique_non_gray)} unique non-gray colors (RGB not all same)")
                        if len(unique_non_gray) <= 20:
                            print(f"Debug: raw_color non-gray colors: {unique_non_gray}")
                        else:
                            print(f"Debug: raw_color non-gray colors (first 20): {unique_non_gray[:20]}")
                    else:
                        print(f"Debug: raw_color has NO non-gray colors (all RGB channels are same)")
                    # 注意：raw_depth 在 render('default') 之后才定义，所以需要在那里检查
            
            if raw_color.dtype == np.float32 or raw_color.dtype == np.float64:
                # 如果是浮点数，转换为 0-255 整数
                print(f"Debug: Converting float color to uint8 (range: [{raw_color.min():.3f}, {raw_color.max():.3f}])")
                matte = (np.clip(raw_color, 0, 1) * 255).astype(np.uint8)
            else:
                # 如果已经是整数，直接使用
                print(f"Debug: Using integer color directly (range: [{raw_color.min()}, {raw_color.max()}])")
                matte = raw_color.astype(np.uint8)
            
            # 添加调试：检查matte的颜色分布（第一个视图）
            if not hasattr(self, '_matte_debug_printed'):
                unique_colors = np.unique(matte.reshape(-1, matte.shape[-1]), axis=0)
                print(f"Debug: matte unique colors count: {len(unique_colors)}")
                if len(unique_colors) <= 20:
                    print(f"Debug: matte unique colors (first 20): {unique_colors[:20]}")
                else:
                    print(f"Debug: matte unique colors (first 20): {unique_colors[:20]}")
                # 检查每个通道的唯一值
                for c in range(min(3, matte.shape[2])):
                    channel_unique = np.unique(matte[:, :, c])
                    print(f"Debug: matte channel {c} unique values: {len(channel_unique)}, sample: {channel_unique[:10] if len(channel_unique) > 10 else channel_unique}")
                self._matte_debug_printed = True
            
            # 确保是 3 通道（RGB）
            if matte.ndim == 2:
                matte = np.stack([matte] * 3, axis=-1)
            elif matte.shape[2] == 4:
                # 如果是 RGBA，只取 RGB
                matte = matte[:, :, :3]
            elif matte.shape[2] == 1:
                # 如果是单通道，复制为 3 通道
                matte = np.repeat(matte, 3, axis=2)
            
            # 关键修复：使用已计算的 faces 和 raw_depth 来过滤背景
            # 注意：faces 已经在上面计算过了（第543行）
            
            # 背景区域（depth == 0 或 faces == -1）设置为白色
            # 使用 raw_depth 来检测背景（深度为0表示没有物体）
            background_mask = (raw_depth == 0) | (faces == -1)
            matte[background_mask] = 255
            
            # 确保数据类型和范围正确
            matte = np.clip(matte, 0, 255).astype(np.uint8)
            
            # 添加调试信息：检查前景区域的颜色和深度
            foreground_mask = ~background_mask
            if np.any(foreground_mask):
                foreground_colors = matte[foreground_mask]
                foreground_depths = raw_depth[foreground_mask]
                # 检查前景颜色的唯一值
                foreground_unique_colors = np.unique(foreground_colors, axis=0)
                print(f"Debug: Foreground color stats - min={foreground_colors.min()}, max={foreground_colors.max()}, mean={foreground_colors.mean():.2f}, unique_colors={len(foreground_unique_colors)}")
                if len(foreground_unique_colors) <= 10:
                    print(f"Debug: Foreground unique colors: {foreground_unique_colors}")
                else:
                    print(f"Debug: Foreground unique colors (first 10): {foreground_unique_colors[:10]}")
                # 检查每个通道的唯一值
                for c in range(min(3, foreground_colors.shape[1])):
                    channel_unique = np.unique(foreground_colors[:, c])
                    print(f"Debug: Foreground channel {c} unique values: {len(channel_unique)}, values: {channel_unique[:10] if len(channel_unique) > 10 else channel_unique}")
                print(f"Debug: Foreground depth stats - min={foreground_depths.min():.3f}, max={foreground_depths.max():.3f}, mean={foreground_depths.mean():.3f}, count={np.count_nonzero(foreground_mask)}")
            else:
                print("Debug: No foreground pixels found!")
                print(f"Debug: raw_depth stats - min={raw_depth.min():.3f}, max={raw_depth.max():.3f}, mean={raw_depth.mean():.3f}, non-zero={np.count_nonzero(raw_depth)}")
                print(f"Debug: faces stats - min={faces.min()}, max={faces.max()}, valid_faces={np.count_nonzero(faces != -1)}")
        else:
            # 在非 uv_map 模式下，需要先计算 faces
            faces = render_faces(raw_faces)
            matte = render_matte(norms, raw_depth, faces, bcent) # use original depth for matte

        return {'norms': norms, 'depth': depth, 'matte': matte, 'faces': faces}


def render_multiview(
    renderer: Renderer,
    camera_generation_method='sphere',
    renderer_args: dict=None,
    sampling_args: dict=None,
    lighting_args: dict=None, 
    lookat_position=np.array([0, 0, 0]),
    verbose=True,
    mesh=None,
    poses=None,
) -> list[Image.Image]:
    """
    多视角渲染函数，支持自适应相机参数；若传入 poses 则使用该组视角，保证与 matte/faces/norms 等索引一致。
    
    Args:
        renderer: Renderer对象
        camera_generation_method: 相机生成方法
        renderer_args: 渲染器参数
        sampling_args: 采样参数（包含radius等）
        lighting_args: 光照参数
        lookat_position: lookat位置
        verbose: 是否显示进度
        mesh: 可选的mesh对象（如果为None，尝试从renderer获取）
        poses: 可选，若提供则直接使用该组相机视角，不再采样（保证 mask_i/face_i/sdf_i/norm_i 视角一致）
    """
    # 尝试获取mesh对象（如果未提供）
    if mesh is None and hasattr(renderer, 'tmesh'):
        mesh = renderer.tmesh
    
    if poses is not None:
        views = np.array(poses)
        if verbose:
            print(f"Using provided poses: {len(views)} views (consistent with matte/faces/norms)")
    else:
        # 检查是否启用自适应相机参数
        adaptive_enabled = False
        if hasattr(renderer, 'config'):
            renderer_config = renderer.config
            adaptive_config = renderer_config.get('adaptive_camera', {})
            adaptive_enabled = adaptive_config.get('enabled', False)
        
        # 如果启用自适应且mesh可用，计算自适应参数
        if adaptive_enabled and mesh is not None:
            from samesh.utils.cameras import compute_adaptive_camera_params
            from omegaconf import OmegaConf
            # 准备配置字典（包含renderer配置和adaptive_camera配置）
            config_dict = {
                'adaptive_camera': adaptive_config,
                'camera_params': renderer_config.get('camera_params', {})
            }
            adaptive_radius, adaptive_lookat = compute_adaptive_camera_params(mesh, config_dict)
            
            # 关键修复：OmegaConf/DictConfig 不允许写入 numpy.float64 等类型
            # 统一转成 Python 原生类型，避免 UnsupportedValueType
            adaptive_radius = float(adaptive_radius)
            adaptive_lookat_arr = np.asarray(adaptive_lookat, dtype=np.float32).reshape(-1)
            lookat_position = adaptive_lookat_arr

            # 更新 sampling_args（可能是 DictConfig），先转为普通 dict 再修改
            if sampling_args is None:
                sampling_args_dict = {}
            elif OmegaConf.is_config(sampling_args):
                sampling_args_dict = OmegaConf.to_container(sampling_args, resolve=True)
            else:
                sampling_args_dict = dict(sampling_args)

            sampling_args_dict = dict(sampling_args_dict)  # 确保可写
            sampling_args_dict['radius'] = adaptive_radius
            sampling_args = sampling_args_dict
            
            if verbose:
                print(f"Adaptive camera: radius={adaptive_radius:.3f}, lookat={adaptive_lookat}")
        
        lookat_position_torch = torch.from_numpy(lookat_position)
        if camera_generation_method == 'sphere':
            views = sample_view_matrices(lookat_position=lookat_position_torch, **sampling_args).numpy()
        else:
            views = sample_view_matrices_polyhedra(camera_generation_method, lookat_position=lookat_position_torch, **sampling_args).numpy()
    
    def compute_lightdir(pose: HomogeneousTransform) -> NumpyTensor[3]:
        """
        """
        lightdir = pose[:3, 3] - (lookat_position)
        return lightdir / np.linalg.norm(lightdir)

    renders = []
    if verbose:
        views = tqdm(views, 'Rendering Multiviews...')
    for pose in views:
        outputs = renderer.render(pose, lightdir=compute_lightdir(pose), **renderer_args)
        outputs['matte'] = Image.fromarray(outputs['matte'])
        outputs['poses'] = pose
        renders.append(outputs)
    return {
        name: [render[name] for render in renders] for name in renders[0].keys()
    }


if __name__ == '__main__':
    from PIL import Image
    from samesh.data.loaders import read_mesh, read_scene, remove_texture, scene2mesh
    from samesh.models.shape_diameter_function import shape_diameter_function, colormap_shape_diameter_function, prep_mesh_shape_diameter_function

    '''
    NOTE:: if you get ctypes.ArgumentError

    https://github.com/mmatl/pyrender/issues/284
    '''
    name = 'potion'
    extension = 'glb'
    source1 = read_mesh(f'/home/ubuntu/data/BackflipMeshes/{name}.{extension}', norm=True)
    #source1 = remove_texture(source1, visual_kind='vertex')
    source1 = prep_mesh_shape_diameter_function(source1)
    source1 = colormap_shape_diameter_function(source1, shape_diameter_function(source1))
    source1.export('test_mesh1.glb')
    source2 = read_scene(f'/home/ubuntu/data/BackflipMeshes/{name}.{extension}', norm=True)
    #source2 = remove_texture(source2, visual_kind='vertex')
    source2 = prep_mesh_shape_diameter_function(source2)
    source2 = colormap_shape_diameter_function(source2, shape_diameter_function(source2))
    source2.export('test_mesh2.glb')
    source3 = read_scene('/home/ubuntu/meshseg/tests/examples/valve.glb', norm=True)
    source3 = remove_texture(source3, visual_kind='vertex') # remove texture for meshlab to export
    source3 = prep_mesh_shape_diameter_function(source3)
    source3 = colormap_shape_diameter_function(source3, shape_diameter_function(source3))
    source3.export('test_mesh3.glb')

    pose = np.array([
        [ 1,  0,  0,  0],
        [ 0,  1,  0,  0],
        [ 0,  0,  1,  2.5],
        [ 0,  0,  0,  1],
    ])

    renderer = Renderer(OmegaConf.create({
        'target_dim': (1024, 1024),
    }))
    
    renderer.set_object(source1)
    renderer.set_camera()
    renders = renderer.render(pose)
    for k, v in renders.items():
        print(k, v.shape)
    image = Image.fromarray(renders['matte'])
    image.save('test_matte_mesh.png')
    image_faceids = colormap_faces(renders['faces'])
    image_faceids.save('test_faceids_mesh.png')
    image_norms = colormap_norms(renders['norms'])
    image_norms.save('test_norms_mesh.png')

    renderer.set_object(source2, smooth=False)
    renderer.set_camera()
    renders = renderer.render(pose, interpolate_norms=True)
    for k, v in renders.items():
        print(k, v.shape)
    image = Image.fromarray(renders['matte'])
    image.save('test_matte_scene.png')
    image_faceids = colormap_faces(renders['faces'])
    image_faceids.save('test_faceids_scene.png')
    image_norms = colormap_norms(renders['norms'])
    image_norms.save('test_norms_scene.png')

    renderer.set_object(source3, smooth=False)
    renderer.set_camera()
    renders = renderer.render(pose, interpolate_norms=True)
    for k, v in renders.items():
        print(k, v.shape)
    image = Image.fromarray(renders['matte'])
    image.save('test_matte_objaverse.png')
    image_faceids = colormap_faces(renders['faces'])
    image_faceids.save('test_faceids_objaverse.png')
    image_norms = colormap_norms(renders['norms'])
    image_norms.save('test_norms_objaverse.png')