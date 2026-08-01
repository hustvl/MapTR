"""Fixed-grid dense keypoint head for Detect-then-Connect map construction."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmcv.cnn import bias_init_with_prob
from mmcv.cnn.bricks.transformer import build_positional_encoding
from mmcv.runner import force_fp32
from mmdet.models import HEADS
from mmdet.models.utils.builder import build_transformer


@HEADS.register_module()
class DensePointHead(nn.Module):
    """Predict map keypoints on a fixed BEV grid.

    The BEV encoder is reused from ``MapTRPerceptionTransformer``.  Unlike
    ``MapTRHead``, this head has no object queries or vector-length limits:
    outputs are dense tensors indexed by the physical BEV grid.
    """

    def __init__(self, transformer, num_classes, in_channels=256, bev_h=200,
                 bev_w=100, pc_range=(-15., -30., -2., 15., 30., 2.),
                 positional_encoding=None, feat_channels=128,
                 heatmap_loss_weight=1.0, offset_loss_weight=1.0,
                 tangent_loss_weight=0.5, validity_loss_weight=0.2,
                 focal_alpha=2.0, focal_beta=4.0, **kwargs):
        super().__init__()
        self.transformer = build_transformer(transformer)
        self.num_classes = int(num_classes)
        self.embed_dims = int(getattr(self.transformer, 'embed_dims', in_channels))
        self.bev_h, self.bev_w = int(bev_h), int(bev_w)
        self.pc_range = tuple(pc_range)
        self.is_dense_point_head = True
        self.heatmap_loss_weight = float(heatmap_loss_weight)
        self.offset_loss_weight = float(offset_loss_weight)
        self.tangent_loss_weight = float(tangent_loss_weight)
        self.validity_loss_weight = float(validity_loss_weight)
        self.focal_alpha = float(focal_alpha)
        self.focal_beta = float(focal_beta)
        self.fp16_enabled = False

        if positional_encoding is None:
            positional_encoding = dict(
                type='LearnedPositionalEncoding', num_feats=self.embed_dims // 2,
                row_num_embed=self.bev_h, col_num_embed=self.bev_w)
        self.positional_encoding = build_positional_encoding(positional_encoding)
        self.bev_embedding = nn.Embedding(self.bev_h * self.bev_w, self.embed_dims)
        self.shared = nn.Sequential(
            nn.Conv2d(self.embed_dims, feat_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(feat_channels), nn.ReLU(inplace=True),
            nn.Conv2d(feat_channels, feat_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(feat_channels), nn.ReLU(inplace=True))
        self.heatmap_head = nn.Conv2d(feat_channels, self.num_classes, 1)
        self.offset_head = nn.Conv2d(feat_channels, 2, 1)
        self.tangent_head = nn.Conv2d(feat_channels, 2, 1)
        self.validity_head = nn.Conv2d(feat_channels, 1, 1)

    def init_weights(self):
        self.transformer.init_weights()
        nn.init.normal_(self.bev_embedding.weight, std=0.01)
        nn.init.constant_(self.heatmap_head.bias, bias_init_with_prob(0.01))
        for module in (self.offset_head, self.tangent_head, self.validity_head):
            nn.init.constant_(module.bias, 0.)

    def _decode_bev(self, mlvl_feats, lidar_feat, img_metas, prev_bev):
        batch_size = mlvl_feats[0].shape[0]
        dtype = mlvl_feats[0].dtype
        bev_queries = self.bev_embedding.weight.to(dtype)
        bev_mask = torch.zeros((batch_size, self.bev_h, self.bev_w),
                               dtype=dtype, device=bev_queries.device)
        bev_pos = self.positional_encoding(bev_mask).to(dtype)
        bev_embed = self.transformer.get_bev_features(
            mlvl_feats, lidar_feat, bev_queries, self.bev_h, self.bev_w,
            grid_length=((self.pc_range[4] - self.pc_range[1]) / self.bev_h,
                         (self.pc_range[3] - self.pc_range[0]) / self.bev_w),
            bev_pos=bev_pos, img_metas=img_metas, prev_bev=prev_bev)
        if bev_embed.ndim != 3:
            raise ValueError('BEV encoder must return [B, H*W, C].')
        return bev_embed.transpose(1, 2).reshape(
            batch_size, self.embed_dims, self.bev_h, self.bev_w)

    @force_fp32(apply_to=('mlvl_feats', 'prev_bev'))
    def forward(self, mlvl_feats, lidar_feat, img_metas, prev_bev=None,
                only_bev=False):
        bev = self._decode_bev(mlvl_feats, lidar_feat, img_metas, prev_bev)
        if only_bev:
            return bev.flatten(2).transpose(1, 2).contiguous()
        features = self.shared(bev)
        return dict(
            bev_embed=bev.flatten(2).transpose(1, 2).contiguous(),
            heatmap_logits=self.heatmap_head(features),
            offset=self.offset_head(features),
            tangent=self.tangent_head(features),
            tangent_validity_logits=self.validity_head(features))

    def _heatmap_loss(self, logits, target):
        prediction = logits.sigmoid().clamp(min=1e-4, max=1. - 1e-4)
        positive = target.eq(1.).float()
        negative = (1. - positive)
        negative_weights = torch.pow(1. - target, self.focal_beta)
        positive_loss = torch.log(prediction) * torch.pow(1. - prediction, self.focal_alpha) * positive
        negative_loss = torch.log(1. - prediction) * torch.pow(prediction, self.focal_alpha) * negative_weights * negative
        normalizer = positive.sum().clamp(min=1.)
        return -(positive_loss.sum() + negative_loss.sum()) / normalizer

    @staticmethod
    def _masked_smooth_l1(prediction, target, mask):
        mask = mask.expand_as(prediction)
        denom = mask.sum().clamp(min=1.)
        return (F.smooth_l1_loss(prediction, target, reduction='none') * mask).sum() / denom

    @force_fp32(apply_to=('preds_dicts',))
    def loss(self, preds_dicts, gt_dense_point_heatmap,
             gt_dense_point_offset, gt_dense_point_tangent,
             gt_dense_point_tangent_validity, gt_dense_point_regression_mask,
             gt_dense_point_collision_mask=None, **kwargs):
        """Compute heatmap, offset, unoriented tangent, and validity losses."""
        heatmap_target = gt_dense_point_heatmap.float()
        offset_target = gt_dense_point_offset.float()
        tangent_target = gt_dense_point_tangent.float()
        validity_target = gt_dense_point_tangent_validity.float()
        regression_mask = gt_dense_point_regression_mask.float()
        if heatmap_target.shape != preds_dicts['heatmap_logits'].shape:
            raise ValueError('Dense point heatmap prediction/target shape mismatch.')
        loss_heatmap = self._heatmap_loss(preds_dicts['heatmap_logits'], heatmap_target)
        loss_offset = self._masked_smooth_l1(preds_dicts['offset'], offset_target, regression_mask)
        tangent_mask = regression_mask * validity_target
        predicted_tangent = F.normalize(preds_dicts['tangent'], dim=1, eps=1e-6)
        target_tangent = F.normalize(tangent_target, dim=1, eps=1e-6)
        cosine = (predicted_tangent * target_tangent).sum(dim=1, keepdim=True).abs()
        loss_tangent = ((1. - cosine) * tangent_mask).sum() / tangent_mask.sum().clamp(min=1.)
        loss_validity = F.binary_cross_entropy_with_logits(
            preds_dicts['tangent_validity_logits'], validity_target,
            reduction='none')
        loss_validity = (loss_validity * regression_mask).sum() / regression_mask.sum().clamp(min=1.)
        return dict(
            loss_point_heatmap=loss_heatmap * self.heatmap_loss_weight,
            loss_point_offset=loss_offset * self.offset_loss_weight,
            loss_point_tangent=loss_tangent * self.tangent_loss_weight,
            loss_point_validity=loss_validity * self.validity_loss_weight)

    @torch.no_grad()
    def get_bboxes(self, preds_dicts, img_metas, rescale=False):
        """Compatibility result: expose dense outputs to custom inference tools."""
        return [dict(
            heatmap=preds_dicts['heatmap_logits'][index].sigmoid(),
            offset=preds_dicts['offset'][index], tangent=preds_dicts['tangent'][index],
            tangent_validity=preds_dicts['tangent_validity_logits'][index].sigmoid())
                for index in range(preds_dicts['heatmap_logits'].shape[0])]
