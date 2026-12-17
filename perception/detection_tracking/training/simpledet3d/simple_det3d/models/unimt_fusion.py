"""UniMT two-way LiDAR/image interaction. Sparse coordinates are always (batch,z,y,x)."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .unimt_mamba import WindowLayer
from ..utils.spconv_utils import spconv


def project(xyz, matrix, image_hw, *, with_depth=False):
    """Project LiDAR metres to pixel centres, then to an align_corners=False grid."""
    height, width = image_hw
    with torch.autocast(xyz.device.type, enabled=False):
        homogeneous = F.pad(xyz.float(), (0, 1), value=1.)
        camera = (matrix[..., :3, :].float() @ homogeneous.unsqueeze(-1)).squeeze(-1)
        depth = camera[..., 2]
        uv = camera[..., :2] / depth.clamp_min(1e-5).unsqueeze(-1)
        grid = torch.stack(((uv[..., 0] + .5) * (2. / width) - 1.,
                            (uv[..., 1] + .5) * (2. / height) - 1.), dim=-1)
        valid = (depth > 1e-5) & (grid.abs() < 1.).all(dim=-1)
        grid = grid.masked_fill(~valid[..., None], 2.)
        return (grid, valid, depth) if with_depth else (grid, valid)


def nearest_patches(xy, depth, batch, hw, radius, offsets):
    """For each patch choose the shallowest of its three closest projections in range."""
    h, w = hw
    cells = xy.round().long()[:, None] + offsets
    x, y = cells.unbind(-1)
    delta = xy[:, None] - cells
    d2 = delta.square().sum(-1)
    mask = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (d2 <= radius ** 2)
    candidate, neighbor = mask.nonzero(as_tuple=True)
    patch = (batch[candidate] * h + y[candidate, neighbor]) * w + x[candidate, neighbor]
    order = d2[candidate, neighbor].argsort(stable=True)
    order = order[patch[order].argsort(stable=True)]
    ids, counts = torch.unique_consecutive(patch[order], return_counts=True)
    starts = counts.cumsum(0) - counts
    k = torch.arange(3, device=xy.device).clamp_max(counts[:, None] - 1)
    top = order[starts[:, None] + k]
    best = top.gather(1, depth[candidate[top]].argmin(1, keepdim=True)).flatten()
    chosen = candidate[best]
    return ids, chosen, delta[chosen, neighbor[best]].abs()


def coalesce(x, coords, shape):
    """Sum coincident tokens for sparse convolutions and retain the map back to each input."""
    d, h, w = shape
    b, z, y, col = coords.unbind(1)
    key = ((b * d + z) * h + y) * w + col
    ids, inverse = torch.unique(key, return_inverse=True)
    coords = torch.stack((ids // (d * h * w), ids // (h * w) % d, ids // w % h, ids % w), 1)
    return x.new_zeros(len(ids), x.size(-1)).index_add_(0, inverse, x), coords, inverse


class PatchMerge(nn.Module):
    """Submanifold convolution, optional sparse expansion and sum pooling."""
    def __init__(self, channels, *, z_only=False, diffusion=0.):
        super().__init__()
        self.z_only = z_only
        self.diffusion = diffusion
        self.conv = spconv.SubMConv3d(channels, channels, 3, padding=1, bias=False)
        self.act = nn.Sequential(nn.LayerNorm(channels), nn.GELU())
        self.norm = nn.LayerNorm(channels)

    def forward(self, x, coords, shape, batch_size):
        # A patch may share a cell with a voxel. spconv requires unique coordinates.
        if not self.z_only:
            x, coords, tokens = coalesce(x, coords, shape)
        sparse = spconv.SparseConvTensor(x.contiguous(), coords.int(), shape, batch_size)
        x = self.act(self.conv(sparse).features)
        n = len(x)
        if self.diffusion:
            scores = x.detach().mean(-1)
            extra = []
            for b in range(batch_size):
                ids = (coords[:, 0] == b).nonzero().flatten()
                top = ids[scores[ids].topk(int(self.diffusion * len(ids))).indices]
                extra.append(coords[top])
            neighbors = torch.cat(extra).repeat_interleave(4, 0)
            neighbors[:, 2:] += coords.new_tensor([[-1, -1], [-1, 1], [1, -1], [1, 1]]).repeat(len(neighbors) // 4, 1)
            neighbors[:, 2].clamp_(0, shape[1] - 1)
            neighbors[:, 3].clamp_(0, shape[2] - 1)
            coords = torch.cat((coords, neighbors))
            x = F.pad(x, (0, 0, 0, len(neighbors)))
        scale = (2, 1, 1) if self.z_only else (2, 2, 2)
        shape = tuple((v + s - 1) // s for v, s in zip(shape, scale))
        coords = coords // coords.new_tensor((1, *scale))
        x, coords, inverse = coalesce(x, coords, shape)
        return self.norm(x), coords, shape, inverse[:n] if self.z_only else inverse[tokens]


def position_mlp(inputs, channels):
    # A single valid projection must also work in training mode.
    return nn.Sequential(nn.Linear(inputs, channels), nn.LayerNorm(channels),
                         nn.ReLU(), nn.Linear(channels, channels))


class MultimodalBlock(nn.Module):
    """Two X/Y encoder layers and two decoder layers with reversed skip connections."""
    def __init__(self, cfg, *, volume):
        super().__init__()
        c = cfg.CHANNELS
        window = cfg.VOXEL_WINDOW if volume else cfg.IMAGE_WINDOW
        group = cfg.VOXEL_GROUP if volume else cfg.IMAGE_GROUP
        self.layers = nn.ModuleList(WindowLayer(cfg, window, group, shifted) for shifted in (False, True) * 2)
        self.positions = nn.ModuleList(position_mlp(3, c) for _ in range(2))
        self.merges = nn.ModuleList(PatchMerge(c) for _ in range(2)) if volume else None
        self.norms = nn.ModuleList(nn.LayerNorm(c) for _ in range(2))

    def forward(self, x, coords, shape, batch_size):
        if not len(x):
            return x
        skips = []
        for i, position in enumerate(self.positions):
            xyz = coords[:, [3, 2, 1]]
            pos = position(((xyz + .5) / xyz.new_tensor(shape[::-1]) * 2 - 1) * math.pi)
            x = self.layers[i](x, coords, shape, pos)
            skip = (x, coords, shape)
            inverse = None
            if self.merges is not None:
                x, coords, shape, inverse = self.merges[i](x, coords, shape, batch_size)
            skips.append((*skip, inverse))
        for i, (skip, prev_coords, prev_shape, inverse) in enumerate(reversed(skips)):
            x = self.layers[i + 2](x, coords, shape)
            if inverse is not None:
                x = x[inverse]
            coords, shape = prev_coords, prev_shape
            x = self.norms[i](x + skip)
        return x


class VoxelImageEncoder(nn.Module):
    def __init__(self, cfg, dataset):
        super().__init__()
        self.image = MultimodalBlock(cfg, volume=False)
        self.volume = MultimodalBlock(cfg, volume=True)
        self.distance = position_mlp(2, cfg.CHANNELS)
        self.radius = cfg.PATCH_RADIUS
        if not math.isfinite(self.radius) or self.radius <= 0:
            raise ValueError('PATCH_RADIUS must be finite and positive')
        reach = math.ceil(self.radius)
        offsets = torch.arange(-reach, reach + 1)
        self.register_buffer('offsets', torch.cartesian_prod(offsets, offsets), persistent=False)
        # Two stride-2 convolutions with z padding 0, followed by pairwise z pooling.
        size = torch.as_tensor(dataset.voxel_size, dtype=torch.float32)
        origin = torch.as_tensor(dataset.point_cloud_range[:3], dtype=torch.float32)
        self.register_buffer('step', size * size.new_tensor([4, 4, 8]), persistent=False)
        self.register_buffer('first', origin + size * size.new_tensor([.5, .5, 5.5]), persistent=False)
        self.odd_z = ((int(dataset.grid_size[2]) - 3) // 4) % 2

    def project_voxels(self, coords, shape, matrix, hw):
        xyz = self.first + coords[:, [3, 2, 1]] * self.step
        if self.odd_z:
            # The final height bin contains just one plane.
            xyz[:, 2] -= (coords[:, 1] == shape[0] - 1) * (self.step[2] / 4)
        grid, valid, depth = project(xyz, matrix[coords[:, 0]], (hw[0] * 16, hw[1] * 16), with_depth=True)
        ids = valid.nonzero().flatten()
        xy = (grid[ids] + 1) * grid.new_tensor([hw[1], hw[0]]) * .5 - .5
        return ids, xy, depth[ids]

    def forward(self, voxels, coords, shape, image, matrix):
        b, c, h, w = image.shape
        patches = image.permute(0, 2, 3, 1).reshape(-1, c)
        idx = torch.arange(len(patches), device=image.device)
        patch_coords = torch.stack((idx // (h * w), torch.zeros_like(idx), idx // w % h, idx % w), 1)
        # LiDAR -> image. Keep every visible voxel even when multiple depths hit one patch.
        ids, xy, _ = self.project_voxels(coords, shape, matrix, (h, w))
        col, row = (xy + .5).long().unbind(1)
        projected = torch.stack((coords[ids, 0], torch.zeros_like(row), row.clamp_max(h - 1), col.clamp_max(w - 1)), 1)
        mixed = self.image(torch.cat((voxels[ids], patches)), torch.cat((projected, patch_coords)),
                           (1, h, w), b)
        voxels = voxels.index_add(0, ids, mixed[:len(ids)])
        patches = patches + mixed[len(ids):]

        # Image -> LiDAR. Search only active cells and their immediate neighbors.
        active = voxels.new_zeros(b, 1, *shape)
        active[coords[:, 0], 0, coords[:, 1], coords[:, 2], coords[:, 3]] = 1
        candidates = F.max_pool3d(active, 3, 1, 1)[:, 0].nonzero()
        visible, xy, depth = self.project_voxels(candidates, shape, matrix, (h, w))
        candidates = candidates[visible]
        ids, nearest, distance = nearest_patches(xy, depth, candidates[:, 0], (h, w), self.radius, self.offsets)
        lifted = patches[ids] + self.distance(distance)
        mixed = self.volume(torch.cat((voxels, lifted)), torch.cat((coords, candidates[nearest])), shape, b)
        patches = patches.index_add(0, ids, mixed[len(voxels):])
        return voxels + mixed[:len(voxels)], patches.view(b, h, w, c).permute(0, 3, 1, 2).contiguous()
