"""Two-stage UniMT adaptation (arXiv:2504.13647v2) with BEV heatmap proposals."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from . import model_utils
from .centerpoint import CenterPoint
from .unimt_backbone import UniMTFusionBackbone
from .unimt_fusion import project
from .unimt_loss import detection_loss
from ..datasets.weak_label_utils import SUPERVISION_SOURCE
from ..utils.precision_utils import fp32_autocast_disabled


class DecoderLayer(nn.Module):
    """Self-attention, multi-modal deformable cross-attention and a feed-forward block."""
    def __init__(self, cfg):
        super().__init__()
        c, self.heads, self.points = cfg.CHANNELS, cfg.NUM_HEADS, cfg.NUM_POINTS
        self.attention = nn.MultiheadAttention(c, self.heads, dropout=cfg.ATTENTION_DROPOUT, batch_first=True)
        self.dropout = nn.Dropout(cfg.ATTENTION_DROPOUT)
        self.offsets = nn.Linear(c, 3 * self.points)
        self.camera = nn.Sequential(nn.Linear(12, c // 2), nn.ReLU(), nn.Linear(c // 2, c),
                                    nn.ReLU(), nn.LayerNorm(c))
        self.lidar_weights = nn.Linear(c, self.heads * self.points)
        self.image_weights = nn.Linear(c, self.heads * 3 * self.points)
        self.lidar_value = nn.Conv2d(c, c, 1)
        self.image_value = nn.Conv2d(c, c, 1)
        for layer in (self.lidar_weights, self.image_weights):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.out = nn.Linear(2 * c, c)
        self.ffn = nn.Sequential(nn.Linear(c, 4 * c), nn.ReLU(), nn.Linear(4 * c, c))
        self.norm1 = nn.LayerNorm(c)
        self.norm2 = nn.LayerNorm(c)
        self.norm3 = nn.LayerNorm(c)

    def sample(self, feature, grid, weights):
        # The query and sampling-point axes are the two output axes of grid_sample.
        b, c = feature.shape[:2]
        values = F.grid_sample(feature, grid, align_corners=False)
        values = values.view(b, self.heads, c // self.heads, *grid.shape[1:3])
        return (values * weights[:, :, None]).sum(-1).reshape(b, c, -1).transpose(1, 2)

    def forward(self, query, pos, valid, centres, bev, pyramid, matrix, image_hw, origin, extent):
        q = query + pos
        update, _ = self.attention(q, q, query, key_padding_mask=~valid, need_weights=False)
        query = self.norm1(query + self.dropout(update))

        # Each 3D offset in metres is shared between LiDAR and all image levels.
        q = query + pos
        b, n = q.shape[:2]
        xyz = centres[:, :, None] + self.offsets(q).reshape(b, n, self.points, 3)
        xy = 2 * (xyz[..., :2] - origin[:2]) / extent[:2] - 1.
        uv, visible = project(xyz, matrix[:, None, None], image_hw)
        logits = self.lidar_weights(q).float().view(b, n, self.heads, self.points).transpose(1, 2)
        lidar = self.sample(self.lidar_value(bev), xy, logits.softmax(-1))
        camera = self.camera(matrix[:, :3].float().flatten(1))
        logits = self.image_weights(q + camera[:, None]).float().view(b, n, self.heads, 3, self.points)
        visible = visible[:, None, :, None, :]
        image_logits = logits.transpose(1, 2).masked_fill(~visible, -1e9)
        weights = image_logits.flatten(-2).softmax(-1).reshape_as(image_logits) * visible
        image = sum(self.sample(self.image_value(f), uv, weights[..., i, :]) for i, f in enumerate(pyramid))
        query = self.norm2(query + self.dropout(self.out(torch.cat((lidar, image), dim=-1))))
        return self.norm3(query + self.ffn(query))


class ProposalDecoder(nn.Module):
    def __init__(self, cfg, dataset):
        super().__init__()
        c = cfg.FUSION.CHANNELS
        self.num_queries = cfg.DECODER.NUM_QUERIES
        if self.num_queries < 1 or cfg.DECODER.NUM_LAYERS < 1:
            raise ValueError('UniMTBEV requires at least one query and decoder layer')
        if not math.isfinite(cfg.DECODER.MATCH_DISTANCE_M) or cfg.DECODER.MATCH_DISTANCE_M <= 0:
            raise ValueError('MATCH_DISTANCE_M must be finite and positive')
        stride = cfg.DENSE_HEAD.TARGET_ASSIGNER_CONFIG.FEATURE_MAP_STRIDE
        nx, ny = (int(v) for v in dataset.grid_size[:2])
        if nx % stride or ny % stride:
            raise ValueError('BEV extents must be divisible by the detection stride')
        self.map_size = (ny // stride, nx // stride)
        bounds = torch.as_tensor(dataset.point_cloud_range, dtype=torch.float32)
        self.register_buffer('origin', bounds[:3], persistent=False)
        self.register_buffer('extent', bounds[3:] - bounds[:3], persistent=False)
        self.register_buffer('step', torch.as_tensor(dataset.voxel_size[:2], dtype=torch.float32) * stride,
                             persistent=False)
        self.project_bev = nn.Conv2d(sum(cfg.BACKBONE_2D.NUM_UPSAMPLE_FILTERS), c, 1)
        self.category = nn.Embedding(len(dataset.class_names), c)
        self.position = nn.Sequential(nn.Linear(8, c), nn.ReLU(), nn.Linear(c, c))
        self.layers = nn.ModuleList(DecoderLayer(cfg.FUSION) for _ in range(cfg.DECODER.NUM_LAYERS))
        self.classifier = nn.Linear(c, len(dataset.class_names))
        self.regressor = nn.Linear(c, 8)
        nn.init.constant_(self.classifier.bias, -4.6)  # About 1% foreground prior per class.
        nn.init.normal_(self.regressor.weight, std=.01)
        nn.init.zeros_(self.regressor.bias)

    @torch.no_grad()
    def proposals(self, dense):
        # Rank per-class local maxima before sigmoid, without a final detection threshold.
        heat = dense['hm'].float()
        if heat.shape[-2:] != self.map_size:
            raise ValueError('BEV feature map and heatmap stride disagree')
        peaks = heat == F.max_pool2d(heat, 3, stride=1, padding=1)
        scores, indices, labels, y, x = model_utils._topk(
            heat.masked_fill(~peaks, -torch.inf), min(self.num_queries, heat.shape[-1] * heat.shape[-2])
        )
        offsets, z, dims, rot = (
            model_utils._gather_feat(dense[key].flatten(2).transpose(1, 2), indices).float()
            for key in ('center', 'center_z', 'dim', 'rot')
        )
        xy = self.origin[:2] + (torch.stack((x, y), -1) + offsets) * self.step
        # Preserve log dimensions and the two rotation components for additive refinement.
        proposals = torch.cat((xy, z, dims, rot), dim=-1)
        return indices, labels, proposals, scores.isfinite()

    def forward(self, features, dense, pyramid, matrix, image_hw):
        indices, labels, proposals, valid = self.proposals(dense)
        centres = proposals[..., :3]
        bev = self.project_bev(features)
        query = model_utils._gather_feat(bev.flatten(2).transpose(1, 2), indices) + self.category(labels)
        pos = self.position(torch.cat(((centres - self.origin) / self.extent, proposals[..., 3:]), -1))
        for layer in self.layers:
            query = layer(query, pos, valid, centres, bev, pyramid, matrix, image_hw, self.origin, self.extent)
        return self.classifier(query).float(), self.regressor(query).float(), proposals, valid

    def decode(self, logits, codes, valid, threshold):
        scores, labels = logits.sigmoid().max(-1)
        centres = codes[..., :3]
        sizes = codes[..., 3:6].exp()
        yaw = torch.atan2(codes[..., 7], codes[..., 6])
        boxes = torch.cat((centres, sizes, yaw[..., None]), -1)
        inside = ((centres >= self.origin) & (centres < self.origin + self.extent)).all(-1)
        keep = valid & inside & (scores >= threshold) & boxes.isfinite().all(-1) & (sizes > 0).all(-1)
        results = []
        for i, mask in enumerate(keep):
            ids = scores[i].argsort(descending=True)
            ids = ids[mask[ids]]
            results.append(dict(pred_boxes=boxes[i, ids], pred_scores=scores[i, ids],
                                pred_labels=labels[i, ids] + 1))
        return results


class UniMTBEV(CenterPoint):
    """Accept standard voxel batches plus float RGB [B,3,H,W] and LiDAR-to-pixel matrices."""
    def build_backbone_3d(self, channels, dataset):
        return UniMTFusionBackbone(self.model_cfg, channels, dataset)

    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg, num_class, dataset)
        cfg = model_cfg.FUSION
        if cfg.CHANNELS < 2 or cfg.NUM_HEADS < 1 or cfg.CHANNELS % cfg.NUM_HEADS or cfg.NUM_POINTS < 1:
            raise ValueError('Positive sampling count and a whole number of channels per head required')
        if self.dense_head.class_names_each_head != [list(dataset.class_names)]:
            raise ValueError('UniMTBEV requires a single heatmap head in dataset class order')
        self.decoder = ProposalDecoder(model_cfg, dataset)

    def _encode(self, batch):
        batch = dict(batch)
        for module in self.module_list[:-1]:
            batch = module(batch)
        # Rounding nearly equal logits to FP16 before local maxima creates false peak ties.
        with fp32_autocast_disabled():
            features, dense = self.dense_head.forward_dense(batch['spatial_features_2d'].float())
        return features, dense, batch['spatial_features_2d'], batch['unimt_pyramid']

    def forward_dense(self, batch):
        """Return the first-stage features and raw maps without selecting or decoding queries."""
        features, dense, _, _ = self._encode(batch)
        return features, dense

    def forward(self, batch_dict):
        _, dense, bev, pyramid = self._encode(batch_dict)
        logits, delta, proposals, valid = self.decoder(bev, dense[0], pyramid, batch_dict['lidar2img'],
                                                       batch_dict['images'].shape[-2:])
        if self.training:
            loss, stats = detection_loss(self.dense_head, self.model_cfg.DECODER, batch_dict,
                                         dense[0], logits, delta, proposals, valid)
            return {'loss': loss}, stats, {}
        results = self.decoder.decode(logits, proposals + delta, valid, self.model_cfg.POST_PROCESSING.SCORE_THRESH)
        # Centre-only and pseudo boxes are not 3D IoU ground truth.
        recall = {}
        if 'gt_boxes' in batch_dict:
            gt = batch_dict['gt_boxes']
            full = gt[..., -1] > 0
            if 'gt_supervision_types' in batch_dict:
                full &= batch_dict['gt_supervision_types'] == SUPERVISION_SOURCE
            if 'gt_box_reg_mask' in batch_dict:
                full &= (batch_dict['gt_box_reg_mask'] > 0).all(-1)
            for i, result in enumerate(results):
                recall = self.generate_recall_record(
                    result['pred_boxes'], recall, 0, {'gt_boxes': gt[i, full[i]][None]},
                    self.model_cfg.POST_PROCESSING.RECALL_THRESH_LIST,
                )
        return results, recall
