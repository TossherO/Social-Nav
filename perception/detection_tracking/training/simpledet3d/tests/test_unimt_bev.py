from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from simple_det3d.datasets.coda_dataset import CodaDataset
from simple_det3d.models import build_model
from simple_det3d.models.unimt_bev import ProposalDecoder, project
from simple_det3d.models.unimt_fusion import nearest_patches
from simple_det3d.models.unimt_loss import match_centres, query_loss
from simple_det3d.models.unimt_mamba import group_indices, selective_scan
from simple_det3d.utils.config import load_config


CONFIG = Path(__file__).resolve().parents[1] / 'configs/unimt_bev_wheelchair.yaml'


class UniMTBEVTest(unittest.TestCase):
    def test_paired_sweeps_keep_time_lags_after_alignment_and_voxelization(self):
        import cv2
        cfg = load_config(CONFIG)
        with TemporaryDirectory() as tmp:
            cfg.DATA_CONFIG.RAW_DATA_PATH = tmp
            cfg.DATA_CONFIG.INFO_PATH.test = []
            dataset = CodaDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=False, root_path=tmp)
            info = dict(lidar_path='current.bin', sweeps=[])
            dataset.infos = [info]
            np.array([[4., .2, .1, 255.]], np.float32).tofile(Path(tmp) / 'current.bin')
            for lag in (.3, .1, .2, .4, -.1):
                transform = np.eye(4)
                transform[0, 3] = lag
                info['sweeps'].append(dict(lidar_path='current.bin', time_lag=lag, transform_matrix=transform))
            with self.assertRaisesRegex(ValueError, 'image_path'):
                dataset[0]
            cv2.imwrite(str(Path(tmp) / 'rgb.png'), np.full((64, 96, 3), [0, 127, 255], np.uint8))
            info.update(image_path='rgb.png', lidar2img=np.eye(4))
            batch = dataset.collate_batch([dataset[0]])
            np.testing.assert_allclose(batch['points'][:, [1, 4, 5]], [[4., 1., 0.], [4.2, 1., .2], [4.1, 1., .1]])
            np.testing.assert_allclose(np.sort(batch['voxels'][:, 0, 4]), [0., .1, .2])
            np.testing.assert_allclose(batch['images'][0, :, 0, 0], [1., 127 / 255, 0.])
            self.assertEqual(batch['lidar2img'].shape, (1, 3, 4))

    def test_scan_matches_stepwise_recurrence_and_gradients(self):
        a = torch.rand(2, 17, 3, 4, requires_grad=True)
        b = torch.randn_like(a, requires_grad=True)
        states = []
        h = 0.
        for decay, write in zip(a.unbind(1), b.unbind(1)):
            h = decay * h + write
            states.append(h)
        actual, expected = selective_scan(a, b), torch.stack(states, 1)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), (a, b)),
                                   torch.autograd.grad(expected.sum(), (a, b)))

    def test_window_padding_is_local_to_each_sample_and_preserves_collisions(self):
        coords = torch.tensor([[2, 0, 1, 0], [0, 0, 1, 0], [2, 0, 1, 0], [2, 0, 0, 1],
                               [0, 0, 0, 1], [2, 0, 5, 1], [2, 0, 0, 2]])
        for groups, restore in group_indices(coords, (1, 6, 6), (3, 3, 1), 4, True):
            self.assertEqual(groups.shape, (3, 4))
            self.assertTrue((coords[groups, 0] == coords[groups[:, :1], 0]).all())
            torch.testing.assert_close(groups.flatten()[restore], torch.arange(len(coords)))

    def test_backprojection_chooses_front_of_three_and_skips_unmatched_patches(self):
        xy = torch.tensor([[.1, 0.], [.2, 0.], [.3, 0.], [.4, 0.], [.05, 0.]])
        offsets = torch.cartesian_prod(torch.arange(-1, 2), torch.arange(-1, 2))
        ids, selected, delta = nearest_patches(xy, torch.tensor([9., 7., 8., 1., 4.]),
                                                torch.tensor([0, 0, 0, 0, 1]), (1, 3), .5, offsets)
        self.assertEqual(ids.tolist(), [0, 3])
        self.assertEqual(selected.tolist(), [1, 4])
        torch.testing.assert_close(delta, xy[selected])

    def test_projection_uses_pixel_centres_and_rejects_invisible_points(self):
        xyz = torch.tensor([[0., 0., 1.], [14., 6., 2.], [8., 1., 1.], [0., 0., -1.]])
        grid, visible = project(xyz, torch.eye(4), (4, 8))
        self.assertEqual(visible.tolist(), [True, True, False, False])
        torch.testing.assert_close(grid[:2], torch.tensor([[-.875, -.75], [.875, .75]]))

    def test_proposals_use_per_class_peaks_and_exclude_padding_from_results(self):
        cfg = load_config(CONFIG)
        cfg.MODEL.DECODER.NUM_QUERIES = 4
        dataset = SimpleNamespace(grid_size=[24, 16, 8], point_cloud_range=[0, -2, -1, 6, 2, 2],
                                  voxel_size=[.25, .25, .375], class_names=cfg.CLASS_NAMES)
        decoder = ProposalDecoder(cfg.MODEL, dataset)
        heat = torch.full((1, 2, 4, 6), -torch.inf)
        heat[0, 0, 1, 3:5] = torch.tensor([-3., -4.])
        heat[0, 1, 1, 4] = -5.
        indices, labels, codes, valid = decoder.proposals(dict(
            hm=heat, center=torch.full((1, 2, 4, 6), .25), center_z=torch.full((1, 1, 4, 6), .5),
            dim=torch.full((1, 3, 4, 6), np.log(2.)), rot=torch.tensor([0., 1.]).view(1, 2, 1, 1).expand(1, 2, 4, 6),
        ))
        self.assertEqual(indices[valid].tolist(), [9, 10])
        self.assertEqual(labels[valid].tolist(), [0, 1])
        torch.testing.assert_close(codes[valid][:, :3], torch.tensor([[3.25, -.75, .5], [4.25, -.75, .5]]))
        logits = torch.tensor([[[1., -1.], [-1., 2.], [4., 4.], [4., 4.]]])
        out = decoder.decode(logits, codes, valid, .3)[0]
        self.assertEqual(out['pred_labels'].tolist(), [2, 1])
        torch.testing.assert_close(out['pred_boxes'][:, 3:6], torch.full((2, 3), 2.))
        torch.testing.assert_close(out['pred_boxes'][:, 6], torch.full((2,), torch.pi / 2))

    def test_greedy_matching_takes_shortest_pair_first_with_a_distance_limit(self):
        proposals = torch.zeros(3, 3, 8)
        proposals[..., 0] = torch.tensor([1.6, 2.1, 2.4])
        valid = torch.tensor([[True, True, False], [True, True, True], [True, True, True]])
        gt = torch.zeros(3, 2, 8)
        gt[..., -1] = 1.
        # Taking (2.1, 2.0) first leaves 1.6 too far from 2.4. No forced reassignment.
        gt[0, :, 0] = torch.tensor([2., 2.4])
        gt[1, :, 0] = torch.tensor([1.6, 2.9])
        gt[2, :, 0] = torch.tensor([2.1, 20.])
        gt[2, 0, -1] = 0.  # Padded ground truth.
        matches = match_centres(proposals, valid, gt, .5)
        self.assertEqual(matches.tolist(), [[-1, 0, -1], [0, -1, 1], [-1, -1, -1]])
        self.assertTrue((match_centres(proposals, valid, gt[:, :0], .5) == -1).all())

    def test_matching_ignores_unknown_geometry_and_unreviewed_background(self):
        cfg = load_config(CONFIG).MODEL.DECODER
        # The closest query in XY has a very different height. The last is padding.
        gt = torch.tensor([[[2., 0., 10., 1., 1., 1., 0., 1.]]])
        proposals = torch.tensor([[[2.1, 0., 0.], [3., 0., 10.], [2., 0., 10.]]])
        proposals = torch.nn.functional.pad(proposals, (0, 5))
        delta = torch.zeros_like(proposals)
        delta[0, 1, 0] = -1.  # A perfect refinement cannot change the first-stage assignment.
        delta.requires_grad_()
        logits = torch.full((1, 3, 2), -1., requires_grad=True)
        valid = torch.tensor([[True, True, False]])
        mask = torch.tensor([[[1., 1., 0., 0., 0., 0., 0., 0.]]])
        weights = torch.ones(1, 1)
        cls, box, count = query_loss(cfg, logits, delta, proposals, valid, gt, weights, weights, mask, torch.zeros(1))
        self.assertEqual(count, 1)
        cls_grad, box_grad = torch.autograd.grad(cls + box, (logits, delta))
        self.assertLess(cls_grad[0, 0, 0].item(), 0.)
        self.assertEqual(cls_grad[:, 1:].count_nonzero().item(), 0)
        self.assertEqual(box_grad.nonzero().tolist(), [[0, 0, 0]])

        # Each class receives a distinct query, with the second at the distance limit.
        pair = gt.repeat(1, 2, 1)
        pair[0, 1, 0] = 2.5
        pair[0, 1, -1] = 2.
        weights = torch.ones(1, 2)
        cls, _, count = query_loss(cfg, logits, delta, proposals, valid, pair, weights, weights,
                                   mask.repeat(1, 2, 1), torch.ones(1))
        self.assertEqual(count, 2)
        gradient = torch.autograd.grad(cls, logits)[0]
        self.assertEqual((gradient < 0).nonzero().tolist(), [[0, 0, 0], [0, 1, 1]])
        self.assertEqual(gradient[0, 2].count_nonzero().item(), 0)

    @unittest.skipUnless(torch.cuda.is_available(), 'Sparse voxel convolutions require CUDA')
    def test_masked_heatmap_backpropagates_to_both_modalities(self):
        cfg = load_config(CONFIG)
        extent = np.array(cfg.DATA_CONFIG.POINT_CLOUD_RANGE, np.float32)
        size = np.array(cfg.DATA_CONFIG.DATA_PROCESSOR[-1].VOXEL_SIZE, np.float32)
        dataset = SimpleNamespace(
            grid_size=np.rint((extent[3:] - extent[:3]) / size).astype(np.int32),
            point_cloud_range=extent, voxel_size=size, class_names=cfg.CLASS_NAMES,
            point_feature_encoder=SimpleNamespace(num_point_features=5),
        )
        model = build_model(cfg.MODEL, len(cfg.CLASS_NAMES), dataset).cuda().train()
        # Two copies of a small cluster about four metres ahead, viewed by a forward camera.
        coords = torch.cartesian_prod(torch.arange(2), torch.arange(10, 26, 5),
                                      torch.arange(136, 170, 5), torch.arange(62, 102, 5)).cuda()
        xyz = (coords[:, [3, 2, 1]] + .5) * torch.tensor(size, device='cuda') + torch.tensor(extent[:3], device='cuda')
        voxels = torch.nn.functional.pad(xyz, (0, 2)).unsqueeze(1).repeat(1, 3, 1)
        voxels[:, :, 4] = xyz.new_tensor([0., .2, .1])
        voxels.requires_grad_()
        images = torch.rand(2, 3, 96, 128, device='cuda', requires_grad=True)
        camera = images.new_tensor([[63.5, -64, 0, 0], [47.5, 0, -64, 0], [1, 0, 0, 0]])
        batch = dict(
            batch_size=2, voxel_coords=coords.int(), voxels=voxels, voxel_num_points=xyz.new_full((len(xyz),), 3),
            images=images, lidar2img=camera.repeat(2, 1, 1),
        )
        # Replay the same stochastic depth masks when matching the target to a peak below.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            features, predictions = model.forward_dense(batch)
        self.assertEqual(set(predictions[0]), {'hm', 'center', 'center_z', 'dim', 'rot'})
        logits = predictions[0]['hm']
        self.assertEqual(features.shape, (2, 64, 76, 76))
        self.assertEqual(logits.shape, (2, 2, 76, 76))
        target = torch.zeros_like(logits)
        target[0, 0, 38, 20] = 1.
        mask = torch.zeros_like(target[:, 0])
        mask[0, 36:41, 18:23] = 1.
        head = model.dense_head
        loss = head.hm_loss_func(head.sigmoid(logits), target, mask=mask)
        grad, *sources = torch.autograd.grad(loss, (logits, features, voxels, images))
        self.assertLess(grad[0, 0, 38, 20].item(), 0.)
        self.assertEqual(grad.masked_select(mask[:, None] == 0).count_nonzero().item(), 0)
        for source in sources:
            self.assertTrue(source.isfinite().all())
            self.assertGreater(source.abs().sum().item(), 0.)
        self.assertGreater(sources[1][:, 1:, 4].abs().sum().item(), 0.)

        gt = images.new_tensor([[[4., 0., 0., .6, .6, 1.6, 0., 1.]], [[0.] * 8]])
        # Place a target near a real peak instead of assuming a random network detects it.
        _, _, proposals, valid = model.decoder.proposals(predictions[0])
        xy = proposals[0, valid[0], :2]
        near = (xy - gt[0, 0, :2]).square().sum(-1).argmin()
        gt[0, 0, :2] = xy[near] + .05
        mask = torch.zeros_like(gt)
        mask[0, 0, :2] = 1.
        result, stats, _ = model(dict(batch, gt_boxes=gt, gt_box_reg_mask=mask,
                                      label_is_exhaustive=images.new_tensor([1., 0.])))
        result['loss'].backward()
        self.assertEqual(stats['query_matches'], 1)
        self.assertGreater(stats['query_cls_loss'], 0.)
        self.assertGreater(stats['query_box_loss'], 0.)
        self.assertEqual(model.decoder.regressor.weight.grad[2:].count_nonzero().item(), 0)
        for branch in (head.heads_list[0].center_z, head.heads_list[0].dim, head.heads_list[0].rot):
            self.assertEqual(branch[-1].weight.grad.count_nonzero().item(), 0)
        for layer in model.decoder.layers:
            self.assertGreater(layer.attention.in_proj_weight.grad.abs().sum().item(), 0.)
            self.assertGreater(layer.offsets.weight.grad.abs().sum().item(), 0.)

        with torch.no_grad():
            results, recall = model.eval()(dict(batch, gt_boxes=gt, gt_box_reg_mask=mask))
        self.assertEqual(recall['gt'], 0)
        self.assertEqual(len(results), 2)
