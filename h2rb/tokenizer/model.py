"""Action-only VAE with one shared encoder and two complete temporal decoders."""
from copy import deepcopy
from pathlib import Path
import json
import torch
from torch import nn
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather
import torch.nn.functional as F
from safetensors.torch import save_file
from .loader import ActionOnlyEncoderV4
from .tokenizer_v4 import ReconDecoderV4


def gather_with_grad(tensor):
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return tensor
    # Sum cross-rank derivatives before DDP averages parameter gradients.
    return torch.cat(all_gather(tensor.contiguous()))


def latent_regularizer(z, domains):
    """Position-wise centroids, population variance hinge, sample covariance."""
    z = gather_with_grad(z.float())
    domains = gather_with_grad(domains.reshape(-1))
    h, r = z[domains == 1], z[domains == 0]
    if len(h) < 2 or len(r) < 2:
        return z.sum() * 0.
    centroid = (h.mean(0) - r.mean(0)).square().mean()
    variance, covariance = z.sum() * 0., z.sum() * 0.
    for source in (h, r):
        x = source.flatten(0, 1)
        variance = variance + F.relu(1.75 - (x.var(0, unbiased=False) + 1e-4).sqrt()).square().mean() / 2
        x = x - x.mean(0)
        cov = x.T @ x / (len(x) - 1)
        covariance = covariance + (cov.square().sum() - cov.diagonal().square().sum()) / (2 * x.shape[-1])
    return centroid + variance + .004 * covariance


class ActionTokenizer(nn.Module):
    def __init__(self, action_dim=15, horizon=16, width=256, depth=4, token_dim=64,
                 reg_weight=.03):
        super().__init__()
        if min(action_dim, horizon, width, depth, token_dim) <= 0 or width % 64:
            raise ValueError('Positive dimensions and width divisible by 64 are required.')
        self.encoder = ActionOnlyEncoderV4(action_dim, horizon, width, 64, depth, token_dim, True)
        robot = ReconDecoderV4(action_dim=action_dim, action_horizon=horizon, emb_dim=width,
                               head_dim=64, depth=depth, pdropout=0.,
                               decoder_mode='self_attention', num_global_tokens=0,
                               num_hand_tokens=0, token_dim=token_dim)
        self.decoders = nn.ModuleDict({'robot': robot, 'human': deepcopy(robot)})
        self.reg_weight = float(reg_weight)
        self.config = dict(action_dim=action_dim, horizon=horizon, width=width, depth=depth,
                           token_dim=token_dim, reg_weight=self.reg_weight)

    def forward(self, actions, domain, return_loss=True):
        if actions.ndim != 3 or actions.shape[1:] != (self.config['horizon'], self.config['action_dim']):
            raise ValueError('Expected normalized action chunks [B,horizon,action_dim].')
        domain = domain.reshape(-1)
        if len(domain) != len(actions) or not torch.all((domain == 0) | (domain == 1)) or not torch.isfinite(actions).all():
            raise ValueError('Actions must be finite and domains must be binary [B].')
        mu = self.encoder(actions)
        logvar = self.encoder.logvar_head(mu).clamp(-8., 8.)
        z = mu + torch.randn_like(mu) * (.5 * logvar).exp() if self.training else mu
        recon = mu.sum() * 0.
        # Both branches participate even in a one-domain DDP microbatch.
        for label, name in ((0, 'robot'), (1, 'human')):
            pred = self.decoders[name](z)
            per_example = (pred.float() - actions.float()).abs().mean((1, 2))
            recon = recon + (per_example * (domain == label)).sum() / len(actions)
        kl = .5 * (mu.float().square() + logvar.float().exp() - 1 - logvar.float()).sum(-1).mean()
        reg = latent_regularizer(z, domain) if self.reg_weight else z.sum() * 0.
        return {'loss': recon + 1e-6 * kl + self.reg_weight * reg,
                'reconstruction_loss': recon.detach(), 'kl_loss': kl.detach(), 'regularization_loss': reg.detach()}

    def save_pretrained(self, destination, stats=None, embodiment_id='shared_prq'):
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        state = {'_is_v4_multiemb': torch.tensor(1), '_is_action_only': torch.tensor(1), '_is_vae': torch.tensor(1)}
        for key, value in self.encoder.state_dict().items():
            if key.startswith('action_encoder.'):
                key = f'action_encoders.{embodiment_id}.' + key[len('action_encoder.'):]
            state[key] = value.detach().cpu().contiguous()
        for name, decoder in self.decoders.items():
            decoder_id = embodiment_id + ('__human' if name == 'human' else '')
            state.update({f'recon_decoders.{decoder_id}.{k}': v.detach().cpu().contiguous()
                          for k, v in decoder.state_dict().items()})
        save_file(state, str(destination / 'model.safetensors'))
        (destination / 'tokenizer_config.json').write_text(json.dumps(self.config, indent=2))
        if stats is not None:
            (destination / 'normalization.json').write_text(json.dumps(stats, indent=2))
