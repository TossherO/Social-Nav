"""Dense box supervision and one-to-one refinement of UniMTBEV proposals."""
import torch
from torch.nn import functional as F

from ..utils.loss_utils import SigmoidFocalClassificationLoss


@torch.no_grad()
def match_centres(proposals, valid, gt, max_distance):
    """Greedily take the shortest remaining XY pair in each frame, in metres.

    Return the GT index per query or -1. The flattened minimum breaks ties by
    query rank and then GT index. No assignment cost depends on the decoder.
    """
    b, q = valid.shape
    n = gt.shape[1]
    matched = torch.full((b, q), -1, device=valid.device, dtype=torch.long)
    distance2 = (proposals[:, :, None, :2] - gt[:, None, :, :2]).square().sum(-1)
    eligible = valid[:, :, None] & (gt[:, None, :, -1] > 0) & (distance2 <= max_distance ** 2)
    distance2.masked_fill_(~eligible, torch.inf)
    frames = torch.arange(b, device=valid.device)
    for _ in range(min(q, n)):
        best, pair = distance2.flatten(1).min(1)
        query, obj = pair // n, pair % n
        # Finished frames have an all-infinite matrix. Keep their previous assignments.
        matched[frames, query] = torch.where(best.isfinite(), obj, matched[frames, query])
        distance2[frames, query, :] = torch.inf
        distance2[frames, :, obj] = torch.inf
    return matched


def query_loss(cfg, logits, delta, proposals, valid, gt, cls_weights, reg_weights, mask, background):
    assigned = match_centres(proposals, valid, gt, cfg.MATCH_DISTANCE_M)
    frame, query = (assigned >= 0).nonzero(as_tuple=True)
    obj = assigned[frame, query]
    boxes = gt[frame, obj]
    matches = len(obj)

    # Only reviewed background and explicitly matched foreground contribute.
    labels = torch.zeros_like(logits)
    labels[frame, query, boxes[:, -1].long() - 1] = 1.
    cls_scale = valid * background[:, None]
    cls_scale[frame, query] = cls_weights[frame, obj]
    cls_loss = SigmoidFocalClassificationLoss()(logits, labels, cls_scale).sum()

    yaw = boxes[:, 6:7]
    codes = torch.cat((boxes[:, :3], boxes[:, 3:6].clamp_min(1e-6).log(), yaw.cos(), yaw.sin()), -1)
    code_mask = mask[frame, obj]
    residual = torch.where(code_mask > 0, codes - proposals[frame, query], 0.)
    error = F.smooth_l1_loss(delta[frame, query], residual, reduction='none', beta=1. / 9.)
    weights = code_mask * reg_weights[frame, obj, None] * delta.new_tensor(cfg.CODE_WEIGHTS)
    box_loss = (error * weights).sum()
    normalizer = max(matches, 1)
    return cfg.CLS_WEIGHT * cls_loss / normalizer, cfg.BOX_WEIGHT * box_loss / normalizer, matches


def detection_loss(head, cfg, batch, dense, logits, delta, proposals, valid):
    """Both stages share object weights, per-code masks and background validity."""
    gt = batch['gt_boxes'].float()
    cls_weights = batch.get('gt_cls_weights', torch.ones_like(gt[..., 0])).float()
    reg_weights = batch.get('gt_reg_weights', torch.ones_like(gt[..., 0])).float()
    mask = batch.get('gt_box_reg_mask', torch.ones_like(gt)).float()
    exhaustive = batch.get('label_is_exhaustive', gt.new_ones(len(gt))).bool().reshape(-1)
    background = batch.get('heatmap_background_weight', exhaustive.float()).float().reshape(-1)
    background = background * exhaustive

    # Keep unknown geometry out of Gaussian radii and log/angle encoding.
    boxes = gt.clone()
    cell = gt.new_tensor(head.voxel_size[:2]) * head.feature_map_stride
    boxes[..., 2] = torch.where(mask[..., 2] > 0, gt[..., 2], 0.)
    boxes[..., 3:5] = torch.where(mask[..., 3:5] > 0, gt[..., 3:5], cell)
    boxes[..., 5] = torch.where(mask[..., 5] > 0, gt[..., 5], 1.)
    boxes[..., 6] = torch.where((mask[..., 6:8] > 0).any(-1), gt[..., 6], 0.)
    targets = head.assign_targets(
        boxes, feature_map_size=dense['hm'].shape[-2:], gt_cls_weights=cls_weights,
        gt_reg_weights=reg_weights, gt_box_reg_mask=mask, label_is_exhaustive=exhaustive,
        heatmap_background_weight=background,
    )
    proposal_loss, stats = head.loss_from_predictions([dense], targets)
    cls_loss, box_loss, matches = query_loss(
        cfg, logits, delta, proposals, valid, boxes, cls_weights, reg_weights, mask, background,
    )
    stats.update(query_cls_loss=cls_loss.item(), query_box_loss=box_loss.item(), query_matches=matches)
    return proposal_loss + cls_loss + box_loss, stats
