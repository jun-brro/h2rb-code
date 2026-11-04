"""Tiny action-expert tests: target replacement, alignment switch, inference parity."""
import unittest
import torch
from transformers.feature_extraction_utils import BatchFeature
from rldx.configs.model.rldx import RLDXConfig
from h2rb.policy.action_model import H2RBActionModel


torch.set_num_threads(1)


class PolicyContract(unittest.TestCase):
    def build(self, alignment, latent):
        cfg = RLDXConfig(backbone_embedding_dim=64, hidden_size=64, input_embedding_dim=64,
            max_state_dim=15, max_action_dim=8, action_horizon=4, max_num_embodiments=2,
            n_cog_tokens=2, num_inference_timesteps=2, state_dropout_prob=0.,
            h2rb_geometry_weight=.2 if alignment else 0., h2rb_geometry_dim=6,
            h2rb_adapter_width=8, h2rb_actlat_mode=latent,
            diffusion_model_cfg=dict(attention_head_dim=64, num_attention_heads=1,
                depth_multi_stream=1, depth_single_stream=1, output_dim=64,
                dropout=0., final_dropout=False, sa_dim=64, vl_dim=64))
        return H2RBActionModel(cfg)

    def batch(self):
        return BatchFeature({'backbone_features': torch.randn(2, 2, 64)}), BatchFeature({
            'state': torch.randn(2, 1, 15), 'embodiment_id': torch.tensor([0, 0]),
            'action': torch.randn(2, 4, 8), 'action_mask': torch.ones(2, 4, 8),
            'actlat_z': torch.randn(2, 4, 8), 'latal_fingertip': torch.randn(2, 6),
            'latal_fingertip_mask': torch.ones(2, 1)})

    def test_switches_change_actual_forward_and_keep_input_immutable(self):
        for alignment, latent in ((False, False), (True, False), (True, True)):
            model = self.build(alignment, latent)
            backbone, batch = self.batch()
            actions = batch.action.clone()
            result = model(backbone, batch)
            self.assertTrue(torch.isfinite(result['loss']))
            self.assertEqual('geometry_loss' in result, alignment)
            result['loss'].backward()
            torch.testing.assert_close(batch.action, actions, rtol=0, atol=0)
            if alignment:
                self.assertGreater(model.latal_heads['fingertip'].readout.weight.grad.abs().sum().item(), 0)
        model = self.build(False, True)
        backbone, batch = self.batch()
        del batch['actlat_z']
        with self.assertRaisesRegex(RuntimeError, 'verified'):
            model(backbone, batch)

    def test_train_and_inference_apply_the_same_adapter(self):
        model = self.build(True, True)
        backbone, batch = self.batch()
        with torch.no_grad():
            model.cog_adapter.fc2.weight.normal_(std=.01)
        expected = model.cog_adapter(model.vlln(backbone.backbone_features))
        features = model._encode_features(backbone, batch)
        torch.testing.assert_close(features.backbone_features, expected)
        torch.testing.assert_close(backbone.backbone_features, backbone['backbone_features'])


if __name__ == '__main__':
    unittest.main()
