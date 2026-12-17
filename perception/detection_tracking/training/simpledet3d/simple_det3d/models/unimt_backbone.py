"""Single-camera ConvNeXtV2 pyramid and sparse UniMT encoder for SimpleDet3D."""
from functools import partial

import torch
from torch import nn

from .backbones_3d import SparseBasicBlock, post_act_block
from .unimt_fusion import PatchMerge, VoxelImageEncoder
from .unimt_mamba import WindowLayer
from ..utils.spconv_utils import spconv, spconv_autocast_inference_fallback


class ChannelNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvNeXtBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.depthwise = nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.expand = nn.Sequential(nn.LayerNorm(c, eps=1e-6), nn.Linear(c, 4 * c), nn.GELU())
        self.gamma = nn.Parameter(torch.zeros(4 * c))
        self.beta = nn.Parameter(torch.zeros(4 * c))
        self.reduce = nn.Linear(4 * c, c)

    def forward(self, x):
        y = self.expand(self.depthwise(x).permute(0, 2, 3, 1))
        # ConvNeXtV2 global response normalization.
        g = torch.linalg.vector_norm(y.float(), dim=(1, 2), keepdim=True)
        response = g / (g.mean(-1, keepdim=True) + 1e-6)
        y = y + self.gamma * y * response + self.beta
        return x + self.reduce(y).permute(0, 3, 1, 2)


def conv_bn_relu(cin, cout, *, up=False):
    conv = nn.ConvTranspose2d(cin, cout, 2, 2) if up else nn.Conv2d(cin, cout, 3, padding=1)
    return nn.Sequential(conv, nn.BatchNorm2d(cout, eps=1e-3, momentum=.01), nn.ReLU())


class ImagePyramid(nn.Module):
    def __init__(self, cfg, channels):
        super().__init__()
        self.register_buffer('mean', torch.tensor([.485, .456, .406])[None, :, None, None], persistent=False)
        self.register_buffer('std', torch.tensor([.229, .224, .225])[None, :, None, None], persistent=False)
        dims = cfg.DIMS
        self.stages = nn.ModuleList()
        for i, (c, depth) in enumerate(zip(dims, cfg.DEPTHS)):
            if i == 0:
                stem = [nn.Conv2d(3, c, 4, 4), ChannelNorm(c, eps=1e-6)]
            else:
                stem = [ChannelNorm(dims[i - 1], eps=1e-6), nn.Conv2d(dims[i - 1], c, 2, 2)]
            self.stages.append(nn.Sequential(*stem, *(ConvNeXtBlock(c) for _ in range(depth))))
        self.up16 = conv_bn_relu(dims[3], dims[2], up=True)
        self.up8 = conv_bn_relu(dims[2], dims[1], up=True)
        self.out = nn.ModuleList(conv_bn_relu(c, channels) for c in dims[1:])

    def forward(self, images):
        x = (images - self.mean) / self.std
        f8 = self.stages[1](self.stages[0](x))
        f16 = self.stages[2](f8)
        f32 = self.stages[3](f16)
        f16 = f16 + self.up16(f32)
        f8 = f8 + self.up8(f16)
        return tuple(layer(feature) for layer, feature in zip(self.out, (f8, f16, f32)))


def lidar_stem(inputs, channels):
    norm = partial(nn.BatchNorm1d, eps=1e-3, momentum=.01)
    layers = [spconv.SubMConv3d(inputs, 16, 3, padding=1, bias=False)]
    for c in (16, 32, 64):
        layers.extend(SparseBasicBlock(c, c, norm_fn=norm, indice_key=f'res{c}') for _ in range(2))
        if c != 64:
            layers.append(post_act_block(c, c * 2, 3, stride=2, padding=(0, 1, 1),
                                         conv_type='spconv', norm_fn=norm))
    layers.append(spconv.SubMConv3d(64, channels, 3, padding=1, bias=False))
    return spconv.SparseSequential(*layers)


class UniMTFusionBackbone(nn.Module):
    def __init__(self, model_cfg, inputs, dataset):
        super().__init__()
        cfg = model_cfg.FUSION
        c = cfg.CHANNELS
        self.shape = tuple(map(int, dataset.grid_size[::-1]))
        depth = (self.shape[0] - 3) // 4
        self.num_point_features = c * ((depth + 3) // 4)
        if self.num_point_features != model_cfg.MAP_TO_BEV.NUM_BEV_FEATURES:
            raise ValueError('Height compression must match the number of encoded height bins')
        self.lidar = lidar_stem(inputs, c)
        self.pyramid = ImagePyramid(model_cfg.IMAGE, c)
        self.image_in = conv_bn_relu(c, c)
        self.image_out = conv_bn_relu(c, c)
        self.before = PatchMerge(c, z_only=True, diffusion=cfg.DIFFUSION_RATIO)
        self.fusion = VoxelImageEncoder(cfg, dataset)
        self.after = PatchMerge(c, z_only=True, diffusion=cfg.DIFFUSION_RATIO)
        self.output = WindowLayer(cfg, (13, 13, 2), cfg.OUTPUT_GROUP, shifted=True)

    def forward(self, batch):
        images, matrix = batch.get('images'), batch.get('lidar2img')
        if (not torch.is_tensor(images) or images.ndim != 4 or not images.is_floating_point()
                or images.shape[:2] != (batch['batch_size'], 3)):
            raise ValueError('UniMTBEV requires paired float RGB images [B,3,H,W]')
        b, _, ih, iw = images.shape
        if (not torch.is_tensor(matrix) or matrix.shape not in ((b, 3, 4), (b, 4, 4))
                or not matrix.is_floating_point()):
            raise ValueError('Provide lidar2img [B,3,4] or [B,4,4] for the current image and LiDAR frames')
        if ih < 32 or iw < 32 or ih % 32 or iw % 32:
            raise ValueError('Image height and width must be multiples of 32')
        if not (matrix[:, :3].isfinite().all() & matrix[:, 2, :3].ne(0).any(-1).all()):
            raise ValueError('lidar2img requires a finite projection with a nonzero depth axis')

        f8, f16, f32 = self.pyramid(images)
        with spconv_autocast_inference_fallback(self):
            sparse = spconv.SparseConvTensor(batch['voxel_features'], batch['voxel_coords'].int(), self.shape, b)
            sparse = self.lidar(sparse)
            x, coords, shape, _ = self.before(sparse.features, sparse.indices.long(), sparse.spatial_shape, b)
            x, fused = self.fusion(x, coords, shape, self.image_in(f16), matrix)
            x, coords, shape, _ = self.after(x, coords, shape, b)
        x = self.output(x, coords, shape)
        batch['unimt_pyramid'] = (f8, self.image_out(fused), f32)
        batch['encoded_spconv_tensor'] = spconv.SparseConvTensor(x, coords.int(), shape, b)
        batch['encoded_spconv_tensor_stride'] = 4
        return batch
