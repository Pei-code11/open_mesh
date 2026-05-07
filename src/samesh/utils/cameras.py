import numpy as np
import torch
import torch.nn.functional as F

from samesh.data.common import NumpyTensor, TorchTensor
from samesh.utils.polyhedra import *


HomogeneousTransform = NumpyTensor['b... 4 4'] | TorchTensor['b... 4 4']


def matrix3x4_to_4x4(matrix3x4: HomogeneousTransform) -> HomogeneousTransform:
    """
    Convert a 3x4 transformation matrix to a 4x4 transformation matrix.
    """
    bottom = torch.zeros_like(matrix3x4[:, 0, :].unsqueeze(-2))
    bottom[..., -1] = 1
    return torch.cat([matrix3x4, bottom], dim=-2)


def view_matrix(
    camera_position: TorchTensor['n... 3'],
    lookat_position: TorchTensor['n... 3'] = torch.tensor([0, 0, 0]),
    up             : TorchTensor['3']      = torch.tensor([0, 1, 0]),
) -> HomogeneousTransform:
    """
    Given lookat position, camera position, and up vector, compute cam2world poses.
    """
    if camera_position.ndim == 1:
        camera_position = camera_position.unsqueeze(0)
    if lookat_position.ndim == 1:
        lookat_position = lookat_position.unsqueeze(0)
    camera_position = camera_position.float()
    lookat_position = lookat_position.float()

    cam_u = up.unsqueeze(0).repeat(len(lookat_position), 1).float().to(camera_position.device)

    # handle degenerate cases
    crossp = torch.abs(torch.cross(lookat_position - camera_position, cam_u, dim=-1)).max(dim=-1).values
    camera_position[crossp < 1e-6] += 1e-6

    cam_z = F.normalize((lookat_position - camera_position), dim=-1)
    cam_x = F.normalize(torch.cross(cam_z, cam_u, dim=-1), dim=-1)
    cam_y = F.normalize(torch.cross(cam_x, cam_z, dim=-1), dim=-1)
    poses = torch.stack([cam_x, cam_y, -cam_z, camera_position], dim=-1) # same as nerfstudio convention [right, up, -lookat]
    poses = matrix3x4_to_4x4(poses)
    return poses


def sample_view_matrices(n: int, radius: float, lookat_position: TorchTensor['3']=torch.tensor([0, 0, 0])) -> HomogeneousTransform:
    """
    Sample n uniformly distributed view matrices spherically with given radius.
    """
    tht = torch.rand(n) * torch.pi * 2
    phi = torch.rand(n) * torch.pi
    world_x = radius * torch.sin(phi) * torch.cos(tht)
    world_y = radius * torch.sin(phi) * torch.sin(tht)
    world_z = radius * torch.cos(phi)
    camera_position = torch.stack([world_x, world_y, world_z], dim=-1)
    lookat_position = lookat_position.unsqueeze(0).repeat(n, 1)
    return view_matrix(
        camera_position.to(lookat_position.device),
        lookat_position,
        up=torch.tensor([0, 1, 0], device=lookat_position.device)
    )


def sample_view_matrices_polyhedra(polygon: str, radius: float, lookat_position: TorchTensor['3']=torch.tensor([0, 0, 0]), **kwargs) -> HomogeneousTransform:
    """
    Sample view matrices according to a polygon with given radius.
    """
    camera_position = torch.from_numpy(eval(polygon)(**kwargs)) * radius
    return view_matrix(
        camera_position.to(lookat_position.device) + lookat_position,
        lookat_position,
        up=torch.tensor([0, 1, 0], device=lookat_position.device)
    )


def cam2world_opengl2pytorch3d(cam2world: HomogeneousTransform) -> HomogeneousTransform:
    """
    Convert OpenGL camera matrix to PyTorch3D camera matrix. Compare view_matrix function with

    https://github.com/facebookresearch/pytorch3d/blob/main/pytorch3d/renderer/cameras.py#L1637
    
    for details regarding convention PyTorch3D uses.
    """
    if isinstance(cam2world, np.ndarray):
        cam2world = torch.from_numpy(cam2world).float()

    world2cam = torch.zeros_like(cam2world)
    world2cam[:3, :3] = cam2world[:3, :3]
    world2cam[:3, 0] = -world2cam[:3, 0]
    world2cam[:3, 2] = -world2cam[:3, 2]
    world2cam[:3, 3] = -world2cam[:3, :3].T @ cam2world[:3, 3]
    return world2cam


def compute_adaptive_camera_params(mesh, config):
    """
    根据mesh的bounding box和配置计算自适应的radius和lookat位置
    
    Args:
        mesh: trimesh对象，包含vertices和faces
        config: 配置字典，包含adaptive_camera相关参数
    
    Returns:
        tuple: (adaptive_radius, lookat_position)
            - adaptive_radius: 计算出的自适应radius
            - lookat_position: lookat位置（numpy array）
    """
    # 获取配置参数，提供默认值
    adaptive_config = config.get('adaptive_camera', {})
    scale_factor = adaptive_config.get('scale_factor', 1.5)
    min_radius = adaptive_config.get('min_radius', 1.0)
    use_bbox_center_as_lookat = adaptive_config.get('use_bbox_center_as_lookat', True)
    consider_fov = adaptive_config.get('consider_fov', True)
    fov_margin = adaptive_config.get('fov_margin', 0.1)
    
    # 获取FOV（从renderer配置或默认值）
    fov_degrees = config.get('camera_params', {}).get('fov', 60)
    if isinstance(fov_degrees, dict):
        fov_degrees = fov_degrees.get('fov', 60)
    
    # 计算bounding box
    bbox_min, bbox_max = mesh.bounds
    bbox_size = bbox_max - bbox_min
    bbox_diagonal = np.linalg.norm(bbox_size)
    bbox_center = (bbox_min + bbox_max) / 2.0
    
    # 计算基于对角线的radius
    radius_diagonal = bbox_diagonal * scale_factor
    
    # 如果考虑FOV，计算基于FOV的最小距离
    radius_fov = None
    if consider_fov:
        max_dimension = np.max(bbox_size)
        fov_rad = np.radians(fov_degrees)
        # distance = (size/2) / tan(fov/2) * (1 + margin)
        radius_fov = (max_dimension / 2.0) / np.tan(fov_rad / 2.0) * (1.0 + fov_margin)
    
    # 取最大值，并确保不小于min_radius
    if radius_fov is not None:
        adaptive_radius = max(radius_diagonal, radius_fov, min_radius)
    else:
        adaptive_radius = max(radius_diagonal, min_radius)
    
    # 确定lookat位置
    if use_bbox_center_as_lookat:
        lookat_position = bbox_center
    else:
        # 使用配置中的lookat（如果未提供则使用原点）
        lookat_position = np.array([0, 0, 0])
    
    # 统一返回类型：radius 用 Python float，lookat 用 float32 ndarray
    adaptive_radius = float(adaptive_radius)
    lookat_position = np.asarray(lookat_position, dtype=np.float32)
    return adaptive_radius, lookat_position


if __name__ == '__main__':
    m = view_matrix(
        torch.tensor([0, 0, 1]).unsqueeze(0), 
        torch.tensor([0, 0, 0]).unsqueeze(0),
    )
    print(m)

    m = view_matrix(
        torch.tensor([0, 0, 1]), 
        torch.tensor([0, 0, 0]),
    )
    print(m)

    for m in sample_view_matrices(10, 1):
        print(m)