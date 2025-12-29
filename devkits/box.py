import numpy as np
import torch


def limit_angle_in_2pi(angle, value_min=-np.pi, value_max=np.pi):
    '''
    :param angle: (N,)
    '''
    assert value_max - value_min == 2 * np.pi
    angle_limited = (angle - value_min) % (2 * np.pi) + value_min
    return angle_limited


def limit_box3d_alpha(box3d, value_min=-np.pi, value_max=np.pi):
    '''
    limit alpha in [-pi, pi)
    :param box3d: (N, 7)
    :return:
    '''
    assert value_max - value_min == 2 * np.pi
    box3d[:, 6] = limit_angle_in_2pi(box3d[:, 6], value_min, value_max)
    return box3d


def box3d_to_corner3d(box3d):
    """Convert box3d to corner3d.
    Args:
        box3d (np.ndarray): (N, 7) x, y, z, length, width, height, alpha
    Returns:
        corner3d (np.ndarray): (N, 8, 3)
        x0y0z0, x0y0z1, x0y1z1, x0y1z0, x1y0z0, x1y0z1, x1y1z1, x1y1z0
        where x0 < x1, y0 < y1, z0 < z1
            2 -------- 6
           /|         /|
          1 -------- 5 .
          | |        | |   ----->x
          . 3 -------- 7
          |/         |/
          0 -------- 4
    """
    corner3d_norm = np.array([
        [-0.5, -0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [-0.5, 0.5, 0.5],
        [-0.5, 0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [0.5, 0.5, -0.5]
    ], dtype=box3d.dtype)
    corner3d_init = box3d[:, 3:6].reshape([-1, 1, 3]) * corner3d_norm.reshape([1, 8, 3])

    num_box3d = box3d.shape[0]

    rotation = np.zeros((num_box3d, 3, 3), dtype=box3d.dtype)
    alpha_sin = np.sin(box3d[:, 6])
    alpha_cos = np.cos(box3d[:, 6])
    rotation[:, 0, 0] = alpha_cos
    rotation[:, 0, 1] = alpha_sin
    rotation[:, 1, 0] = -alpha_sin
    rotation[:, 1, 1] = alpha_cos
    rotation[:, 2, 2] = 1

    transform = box3d[:, :3].reshape((num_box3d, 1, 3))

    corner3d = np.matmul(corner3d_init, rotation) + transform

    return corner3d


def boxbev_to_cornerbev(boxbev):
    """Convert boxbev to cornerbev.
    Args:
        boxbev (np.ndarray): (N, 5) x, y, length, width, alpha
    Returns:
        cornerbev (np.ndarray): (N, 4, 2)
        x0y0, x0y0, x1y1, x1y0
        where x0 < x1, y0 < y1
            1 ------ 2
           /        /  ------>x
          0 ------ 3
    """
    cornerbev_norm = np.array([
        [-0.5, -0.5],
        [-0.5, 0.5],
        [0.5, 0.5],
        [0.5, -0.5]
    ], dtype=boxbev.dtype)
    cornerbev_init = boxbev[:, 2:4].reshape([-1, 1, 2]) * cornerbev_norm.reshape([1, 4, 2])

    num_boxbev = boxbev.shape[0]

    rotation = np.zeros((num_boxbev, 2, 2), dtype=boxbev.dtype)
    alpha_sin = np.sin(boxbev[:, 4])
    alpha_cos = np.cos(boxbev[:, 4])
    rotation[:, 0, 0] = alpha_cos
    rotation[:, 0, 1] = alpha_sin
    rotation[:, 1, 0] = -alpha_sin
    rotation[:, 1, 1] = alpha_cos

    transform = boxbev[:, :2].reshape((num_boxbev, 1, 2))

    cornerbev = np.matmul(cornerbev_init, rotation) + transform

    return cornerbev


def box3d_to_cornerbev(box3d):
    """Convert box3d to corner3d.
    Args:
        box3d (np.ndarray): (N, 7) x, y, z, length, width, height, alpha
    Returns:
        cornerbev (np.ndarray): (N, 4, 2)
    """
    boxbev = box3d[:, [0, 1, 3, 4, 6]]
    cornerbev = boxbev_to_cornerbev(boxbev)
    return cornerbev


def points_in_box3d(points, box3d, return_mask=False):
    """Find points in box3d.
    Args:
        points (np.ndarray): (N, 3 + C) x, y, z, ...
        box3d (np.ndarray): (K, 7) x, y, z, length, width, height, alpha
    Returns:
        points_in_box3d (np.ndarray): (M, 3 + C) x, y, z, ...
        return_mask (bool): whether to return mask
    """
    xyz = points[:, :3]  # (N, 3)
    xyz = np.expand_dims(xyz, axis=0)  # (1, N, 3)

    off = box3d[:, :3]  # (K, 3)
    off = np.expand_dims(off, axis=1)  # (K, 1, 3)

    rot = np.eye(3, dtype=box3d.dtype)  # (3, 3)
    rot = np.tile(np.expand_dims(rot, axis=0), (len(box3d), 1, 1))  # (K, 3, 3)
    rot[:, 0, 0] = np.cos(box3d[:, 6])
    rot[:, 0, 1] = -np.sin(box3d[:, 6])
    rot[:, 1, 0] = np.sin(box3d[:, 6])
    rot[:, 1, 1] = np.cos(box3d[:, 6])

    xyz_base = np.matmul(xyz - off, rot)  # (K, N, 3)

    length = box3d[:, 3].reshape(-1, 1)  # (K, 1)
    width = box3d[:, 4].reshape(-1, 1)  # (K, 1)
    height = box3d[:, 5].reshape(-1, 1)  # (K, 1)

    mask = (xyz_base[:, :, 0] >= -length / 2) & (xyz_base[:, :, 0] <= length / 2) & \
           (xyz_base[:, :, 1] >= -width / 2) & (xyz_base[:, :, 1] <= width / 2) & \
           (xyz_base[:, :, 2] >= -height / 2) & (xyz_base[:, :, 2] <= height / 2)  # (K, N)

    if return_mask:
        return mask
    else:
        mask_in_box3d = mask.any(axis=0)  # (N,)
        points_in_box3d = points[mask_in_box3d]
        return points_in_box3d


def points_in_box3d_gpu(points, box3d, return_mask=False):
    """Find points in box3d.
    Args:
        points (torch.Tensor): (N, 3 + C) x, y, z, ...
        box3d (torch.Tensor): (K, 7) x, y, z, length, width, height, alpha
    Returns:
        points_in_box3d (torch.Tensor): (M, 3 + C) x, y, z, ...
        return_mask (bool): whether to return mask
    """
    xyz = points[:, :3]  # (N, 3)
    xyz = torch.unsqueeze(xyz, dim=0)  # (1, N, 3)

    off = box3d[:, :3]  # (K, 3)
    off = torch.unsqueeze(off, dim=1)  # (K, 1, 3)

    rot = torch.eye(3, dtype=box3d.dtype, device=box3d.device)  # (3, 3)
    rot = torch.tile(torch.unsqueeze(rot, dim=0), (len(box3d), 1, 1))  # (K, 3, 3)
    rot[:, 0, 0] = torch.cos(box3d[:, 6])
    rot[:, 0, 1] = -torch.sin(box3d[:, 6])
    rot[:, 1, 0] = torch.sin(box3d[:, 6])
    rot[:, 1, 1] = torch.cos(box3d[:, 6])

    xyz_base = torch.matmul(xyz - off, rot)  # (K, N, 3)

    length = box3d[:, 3].reshape(-1, 1)  # (K, 1)
    width = box3d[:, 4].reshape(-1, 1)  # (K, 1)
    height = box3d[:, 5].reshape(-1, 1)  # (K, 1)

    mask = (xyz_base[:, :, 0] >= -length / 2) & (xyz_base[:, :, 0] <= length / 2) & \
           (xyz_base[:, :, 1] >= -width / 2) & (xyz_base[:, :, 1] <= width / 2) & \
           (xyz_base[:, :, 2] >= -height / 2) & (xyz_base[:, :, 2] <= height / 2)  # (K, N)

    if return_mask:
        return mask
    else:
        mask_in_box3d = mask.any(dim=0)  # (N,)
        points_in_box3d = points[mask_in_box3d]
        return points_in_box3d


def points_in_boxbev(points, boxbev, return_mask=False):
    """Find points in boxbev.
    Args:
        points (np.ndarray): (N, 2 + C) x, y, ...
        boxbev (np.ndarray): (K, 5) x, y, length, width, alpha
    Returns:
        points_in_boxbev (np.ndarray): (M, 2 + C) x, y, ...
        return_mask (bool): whether to return mask
    """
    xy = points[:, :2]  # (N, 2)
    xy = np.expand_dims(xy, axis=0)  # (1, N, 2)

    off = boxbev[:, :2]  # (K, 2)
    off = np.expand_dims(off, axis=1)  # (K, 1, 2)

    rot = np.eye(2, dtype=boxbev.dtype)  # (2, 2)
    rot = np.tile(np.expand_dims(rot, axis=0), (len(boxbev), 1, 1))  # (K, 2, 2)
    rot[:, 0, 0] = np.cos(boxbev[:, 4])
    rot[:, 0, 1] = -np.sin(boxbev[:, 4])
    rot[:, 1, 0] = np.sin(boxbev[:, 4])
    rot[:, 1, 1] = np.cos(boxbev[:, 4])

    xy_base = np.matmul(xy - off, rot)  # (K, N, 2)

    length = boxbev[:, 2].reshape(-1, 1)  # (K, 1)
    width = boxbev[:, 3].reshape(-1, 1)  # (K, 1)

    mask = (xy_base[:, :, 0] >= -length / 2) & (xy_base[:, :, 0] <= length / 2) & \
           (xy_base[:, :, 1] >= -width / 2) & (xy_base[:, :, 1] <= width / 2)  # (K, N)

    if return_mask:
        return mask
    else:
        mask_in_boxbev = mask.any(axis=0)  # (N,)
        points_in_boxbev = points[mask_in_boxbev]
        return points_in_boxbev


def points_in_boxbev_gpu(points, boxbev, return_mask=False):
    """Find points in boxbev.
    Args:
        points (torch.Tensor): (N, 2 + C) x, y, ...
        boxbev (torch.Tensor): (K, 5) x, y, length, width, alpha
    Returns:
        points_in_boxbev (torch.Tensor): (M, 2 + C) x, y, ...
        return_mask (bool): whether to return mask
    """
    xy = points[:, :2]  # (N, 2)
    xy = torch.unsqueeze(xy, dim=0)  # (1, N, 2)

    off = boxbev[:, :2]  # (K, 2)
    off = torch.unsqueeze(off, dim=1)  # (K, 1, 2)

    rot = torch.eye(2, dtype=boxbev.dtype, device=boxbev.device)  # (2, 2)
    rot = torch.tile(torch.unsqueeze(rot, dim=0), (len(boxbev), 1, 1))  # (K, 2, 2)
    rot[:, 0, 0] = torch.cos(boxbev[:, 4])
    rot[:, 0, 1] = -torch.sin(boxbev[:, 4])
    rot[:, 1, 0] = torch.sin(boxbev[:, 4])
    rot[:, 1, 1] = torch.cos(boxbev[:, 4])

    xy_base = torch.matmul(xy - off, rot)  # (K, N, 2)

    length = boxbev[:, 2].reshape(-1, 1)  # (K, 1)
    width = boxbev[:, 3].reshape(-1, 1)  # (K, 1)

    mask = (xy_base[:, :, 0] >= -length / 2) & (xy_base[:, :, 0] <= length / 2) & \
           (xy_base[:, :, 1] >= -width / 2) & (xy_base[:, :, 1] <= width / 2)  # (K, N)

    if return_mask:
        return mask
    else:
        mask_in_boxbev = mask.any(dim=0)  # (N,)
        points_in_boxbev = points[mask_in_boxbev]
        return points_in_boxbev
