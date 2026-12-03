"""Conservative image-space covers for finite seed boxes in calibrated RGBA views."""

import numpy as np


def seed_positions(points, half_extent):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("points must be finite world-space positions with shape (N,3)")
    if not np.isfinite(half_extent) or half_extent <= 0:
        raise ValueError("half_extent must be positive and finite")
    return points


def silhouette_views(views):
    count = 0
    for projection, alpha in views:
        count += 1
        p = np.asarray(projection, dtype=np.float64)
        alpha = np.asarray(alpha)
        if p.shape != (4, 4) or not np.isfinite(p).all():
            raise ValueError("expected a finite row-vector view-projection matrix")
        if alpha.dtype != np.uint8 or alpha.ndim != 2 or not all(1 <= n <= 4096 for n in alpha.shape):
            raise ValueError("alpha must be a 2D uint8 mask with axes in 1..4096")
        yield p, np.ascontiguousarray(alpha)
    if not count:
        raise ValueError("at least one calibrated silhouette is required")


def silhouette_queries(points, views, half_extent):
    """Yield alpha and (x0,y0,x1,y1,LOD) in mip-cell coordinates, or LOD -1 for unknown."""
    points = seed_positions(points, half_extent)
    for p, alpha in silhouette_views(views):
        h, w = alpha.shape
        clip = points @ p[:3] + p[3]
        radius = half_extent * abs(p[:3]).sum(axis=0)
        wlo, whi = clip[:, 3:4] - radius[3], clip[:, 3:4] + radius[3]
        # The eye, near and far planes must all leave the complete box in view.
        valid = ((wlo[:, 0] > 0) & (clip[:, 2] > radius[2]) &
                 (clip[:, 3] - clip[:, 2] > half_extent * abs(p[:3, 3] - p[:3, 2]).sum()))
        wlo = np.where(valid[:, None], wlo, 1.)
        whi = np.where(valid[:, None], whi, 1.)
        lower, upper = clip[:, :2] - radius[:2], clip[:, :2] + radius[:2]
        lower = np.minimum(lower / wlo, lower / whi)
        upper = np.maximum(upper / wlo, upper / whi)
        valid &= ((lower >= -1) & (upper <= 1)).all(axis=1)
        size = np.array([w, h])
        # Round outwards around pixel centres, then include complete mip cells.
        lo = np.clip(np.floor((np.clip(lower, -1, 1) + 1) * size / 2 - .5), 0, size-1).astype(np.int32)
        hi = np.clip(np.ceil((np.clip(upper, -1, 1) + 1) * size / 2 - .5), 0, size-1).astype(np.int32)
        level = np.frexp((hi - lo).max(axis=1))[1].astype(np.int32)
        cells = np.column_stack((lo >> level[:, None], hi >> level[:, None], np.where(valid, level, -1)))
        yield alpha, cells.astype(np.int32, copy=False)


def integral_seed_mask(points, views, *, half_extent, device):
    """Independent Torch reference: test the same cell covers using a summed-area table."""
    import torch
    import torch.nn.functional as F

    keep = torch.ones(len(points), dtype=torch.bool, device=device)
    for alpha, cells in silhouette_queries(points, views, half_extent):
        h, w = alpha.shape
        mask = torch.from_numpy(alpha).to(device) != 0
        integral = F.pad(mask.cumsum(0, dtype=torch.int32).cumsum(1, dtype=torch.int32), (1, 0, 1, 0))
        x0, y0, x1, y1, level = torch.as_tensor(cells, device=device).long().unbind(1)
        shift = level.clamp_min(0)
        x0, y0 = x0 << shift, y0 << shift
        x1, y1 = ((x1 + 1) << shift).clamp_max(w), ((y1 + 1) << shift).clamp_max(h)
        occupied = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
        keep &= (level < 0) | (occupied > 0)
    return keep.cpu().numpy()
