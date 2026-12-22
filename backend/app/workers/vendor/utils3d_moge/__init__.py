"""Minimal stand-in for utils3d-moge (MIT, EasternJournalist): only the functions MoGe-2 inference calls.

The full package pulls in moderngl and more; the photo-to-3D worker only needs these few torch helpers.
"""
from types import SimpleNamespace

import torch
import torch.nn.functional as F


def uv_map(*size, top=0.0, left=0.0, bottom=1.0, right=1.0, dtype=torch.float32, device=None):
    if len(size) == 1 and isinstance(size[0], tuple):
        height, width = size[0]
    else:
        height, width = size
    u = torch.linspace(left + 0.5 / width * (right - left), right - 0.5 / width * (right - left), width, dtype=dtype, device=device)
    v = torch.linspace(top + 0.5 / height * (bottom - top), bottom - 0.5 / height * (bottom - top), height, dtype=dtype, device=device)
    return torch.stack(torch.meshgrid(u, v, indexing="xy"), dim=-1)


def intrinsics_from_focal_center(fx, fy, cx, cy):
    fx = torch.as_tensor(fx)
    fy, cx, cy = (torch.as_tensor(v, dtype=fx.dtype, device=fx.device).expand_as(fx) for v in (fy, cx, cy))
    zeros, ones = torch.zeros_like(fx), torch.ones_like(fx)
    return torch.stack([fx, zeros, cx, zeros, fy, cy, zeros, zeros, ones], dim=-1).unflatten(-1, (3, 3))


def depth_map_to_point_map(depth, intrinsics, extrinsics=None):
    """OpenCV convention: x right, y down, z forward; uv normalised to [0, 1]."""
    if extrinsics is not None:
        raise NotImplementedError("extrinsics are not supported in this shim")
    height, width = depth.shape[-2:]
    uv = uv_map(height, width, dtype=depth.dtype, device=depth.device)
    k = intrinsics[..., None, None, :, :]
    fx, fy, cx, cy = k[..., 0, 0], k[..., 1, 1], k[..., 0, 2], k[..., 1, 2]
    x = (uv[..., 0] - cx) / fx * depth
    y = (uv[..., 1] - cy) / fy * depth
    return torch.stack([x, y, depth], dim=-1)


def sliding_window(x, window_size, stride=1, dim=None, **_):
    if dim is None:
        dim = tuple(range(x.ndim))
    if isinstance(dim, int):
        dim = (dim,)
    if isinstance(window_size, int):
        window_size = (window_size,) * len(dim)
    if isinstance(stride, int):
        stride = (stride,) * len(dim)
    for d, w, s in zip(dim, window_size, stride):
        x = x.unfold(d % x.ndim, w, s)
    return x


pt = torch_ = SimpleNamespace(
    uv_map=uv_map,
    intrinsics_from_focal_center=intrinsics_from_focal_center,
    depth_map_to_point_map=depth_map_to_point_map,
    sliding_window=sliding_window,
)
np = SimpleNamespace()  # numpy helpers are not used by MoGe-2 inference
