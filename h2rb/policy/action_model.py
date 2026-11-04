"""RLDX action expert with independently selectable geometry and latent targets."""
from transformers.feature_extraction_utils import BatchFeature
import torch
from torch import nn
from rldx.utils.dist import rank_zero_print as _print

from rldx.model.core.rldx import RLDXActionModel
from .geometry import ResidualCogAdapter, GeometryReadout, geometry_loss


class H2RBActionModel(RLDXActionModel):
    def __init__(self, config):
        super().__init__(config)
        self.geometry_weight = float(getattr(config, 'h2rb_geometry_weight', 0.))
        self.actlat_mode = bool(getattr(config, 'h2rb_actlat_mode', False))
        if self.geometry_weight < 0:
            raise ValueError('Geometry loss weight cannot be negative.')
        self.cog_adapter = None
        self.latal_heads = nn.ModuleDict()
        if self.geometry_weight:
            self.cog_adapter = ResidualCogAdapter(config.backbone_embedding_dim,
                                                getattr(config, 'h2rb_adapter_width', 256))
            self.latal_heads['fingertip'] = GeometryReadout(
                config.backbone_embedding_dim, getattr(config, 'h2rb_geometry_dim', 24))
        _print(f'[H2RB] geometry_weight={self.geometry_weight} act=silu latent_actions={self.actlat_mode}')
        if self.actlat_mode and (self._rtc.enabled_training() or self._rtc.enabled_inference()):
            raise ValueError('Latent tokens do not support physical-action RTC prefix inpainting.')

    def process_backbone_output(self, backbone_output):
        output = super().process_backbone_output(BatchFeature(dict(backbone_output)))
        if self.cog_adapter is not None:
            output['backbone_features'] = self.cog_adapter(output['backbone_features'])
        return output

    def forward(self, backbone_output, action_input):
        action_input = BatchFeature(dict(action_input))
        if self.actlat_mode:
            if 'actlat_z' not in action_input:
                raise RuntimeError('Latent mode requires a verified posterior-mean cache.')
            z = action_input['actlat_z'].to(action_input.action)
            if z.shape[1:] != (self.action_horizon, self.action_dim) or not torch.isfinite(z).all():
                raise ValueError('Invalid cached latent target shape or values.')
            action_input['action'] = z
            action_input['action_mask'] = torch.ones_like(z)
        result = super().forward(backbone_output, action_input)
        if self.geometry_weight:
            if 'latal_fingertip' not in action_input or 'latal_fingertip_mask' not in action_input:
                raise RuntimeError('Geometry alignment requires targets and explicit validity.')
            n_cog = int(getattr(self.config, 'n_cog_tokens', result['backbone_features'].shape[1]))
            pred = self.latal_heads['fingertip'](result['backbone_features'][:, :n_cog])
            loss = geometry_loss(pred, action_input['latal_fingertip'],
                                 action_input['latal_fingertip_mask'],
                                 action_input.get('latal_fingertip_dim_mask'))
            result['loss'] = result['loss'] + self.geometry_weight * loss
            result['geometry_loss'] = loss.detach()
        return result


def install():
    """Install before constructing RLDX; the upstream backbone and expert stay intact."""
    import rldx.model.core.rldx as core
    core.RLDXActionModel = H2RBActionModel
