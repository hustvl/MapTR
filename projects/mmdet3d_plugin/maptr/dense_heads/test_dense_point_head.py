"""Contract tests for DensePointHead losses without a BEV encoder build."""
import unittest

import torch

from projects.mmdet3d_plugin.maptr.dense_heads.dense_point_head import DensePointHead


class DensePointHeadLossTest(unittest.TestCase):

    def _head(self):
        head = DensePointHead.__new__(DensePointHead)
        torch.nn.Module.__init__(head)
        head.heatmap_loss_weight = 1.0
        head.offset_loss_weight = 1.0
        head.tangent_loss_weight = 0.5
        head.validity_loss_weight = 0.2
        head.focal_alpha = 2.0
        head.focal_beta = 4.0
        return head

    def test_losses_are_finite_and_differentiable(self):
        head = self._head()
        logits = torch.zeros((2, 3, 4, 5), requires_grad=True)
        offset = torch.randn((2, 2, 4, 5), requires_grad=True)
        tangent = torch.randn((2, 2, 4, 5), requires_grad=True)
        validity_logits = torch.zeros((2, 1, 4, 5), requires_grad=True)
        heatmap = torch.zeros((2, 3, 4, 5))
        heatmap[:, 1, 1, 2] = 1.
        mask = torch.zeros((2, 1, 4, 5))
        mask[:, :, 1, 2] = 1.
        tangent_target = torch.zeros((2, 2, 4, 5))
        tangent_target[:, 0, 1, 2] = 1.
        validity = mask.clone()
        losses = head.loss(
            dict(heatmap_logits=logits, offset=offset, tangent=tangent,
                 tangent_validity_logits=validity_logits),
            heatmap, torch.zeros_like(offset), tangent_target, validity, mask)
        total = sum(losses.values())
        self.assertTrue(torch.isfinite(total).item())
        total.backward()
        self.assertIsNotNone(logits.grad)
        self.assertIsNotNone(offset.grad)
        self.assertIsNotNone(tangent.grad)
        self.assertIsNotNone(validity_logits.grad)

    def test_reversed_axis_has_zero_tangent_loss(self):
        head = self._head()
        tangent = torch.zeros((1, 2, 2, 2))
        tangent[:, 0] = -1.
        target = torch.zeros_like(tangent)
        target[:, 0] = 1.
        mask = torch.ones((1, 1, 2, 2))
        loss = head.loss(
            dict(heatmap_logits=torch.zeros((1, 1, 2, 2)),
                 offset=torch.zeros((1, 2, 2, 2)), tangent=tangent,
                 tangent_validity_logits=torch.zeros((1, 1, 2, 2))),
            torch.zeros((1, 1, 2, 2)), torch.zeros((1, 2, 2, 2)),
            target, mask, mask)['loss_point_tangent']
        self.assertLess(loss.item(), 1e-6)


if __name__ == '__main__':
    unittest.main()
