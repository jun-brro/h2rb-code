"""Strict, deterministic action-only tokenizer loading and decoder selection."""
from __future__ import annotations
import hashlib
from pathlib import Path
from typing import Optional
import torch
from torch import nn
from .tokenizer_v4 import ActionEncoderV4, ReconDecoderV4

def remap_to_single_embodiment(state_dict: dict, name: str, decoder_name: str | None=None) -> dict:
    decoder_name = decoder_name or name
    pfx_ae = f'action_encoders.{name}.'
    pfx_rd = f'recon_decoders.{decoder_name}.'
    emb_class_token = None
    if '_use_emb_class_token' in state_dict:
        id_key = f'_class_token_id__{name}'
        if id_key not in state_dict:
            raise KeyError(f'class-token checkpoint missing {id_key!r} for embodiment {name!r}')
        cid = int(state_dict[id_key].item())
        base_n = state_dict['embodiment_class_token'].shape[0] if 'embodiment_class_token' in state_dict else 0
        if 'finetuning_class_token' in state_dict and cid >= base_n:
            emb_class_token = state_dict['finetuning_class_token'][cid - base_n].clone()
        else:
            emb_class_token = state_dict['embodiment_class_token'][cid].clone()
    out: dict = {}
    found = False
    found_dec = False
    for (k, v) in state_dict.items():
        if k.startswith(pfx_ae):
            out['encoder.action_encoder.' + k[len(pfx_ae):]] = v
            found = True
        elif k.startswith(pfx_rd):
            out['recon_decoder.' + k[len(pfx_rd):]] = v
            found_dec = True
        elif k.startswith('joint.'):
            out['encoder.joint.' + k[len('joint.'):]] = v
        elif k.startswith('output_layernorm.'):
            out['encoder.output_layernorm.' + k[len('output_layernorm.'):]] = v
        elif k.startswith('output_down_proj.'):
            out['encoder.output_down_proj.' + k[len('output_down_proj.'):]] = v
        elif k.startswith('logvar_head.'):
            out['encoder.logvar_head.' + k[len('logvar_head.'):]] = v
        elif k.startswith(('action_encoders.', 'recon_decoders.', 'dino_decoder.')):
            continue
        elif k in ('_is_vae', '_dino_final_norm', '_is_action_only'):
            out[k] = v
    if not found:
        avail = sorted({k.split('.')[1] for k in state_dict if k.startswith('action_encoders.')})
        raise ValueError(f'embodiment_id {name!r} not in checkpoint; available: {avail}')
    if not found_dec:
        avail = sorted({k.split('.')[1] for k in state_dict if k.startswith('recon_decoders.')})
        raise ValueError(f'decoder_id {decoder_name!r} not in checkpoint; available: {avail}')
    if emb_class_token is not None:
        out['encoder.embodiment_class_token'] = emb_class_token
    return out

def _resolve_head_dim(emb_dim: int, override: Optional[int]) -> int:
    if override is not None:
        return int(override)
    for hd in (64, 128, 32):
        if emb_dim % hd == 0:
            return hd
    return 64

def _depth(state_dict: dict, prefix: str, idx_pos: int) -> int:
    n = 0
    for k in state_dict:
        if k.startswith(prefix):
            n = max(n, int(k.split('.')[idx_pos]) + 1)
    return n

class ActionOnlyEncoderV4(nn.Module):

    def __init__(self, action_dim: int, action_horizon: int, emb_dim: int, head_dim: int, encoder_depth: int, token_dim: int, use_vae: bool):
        super().__init__()
        self.action_dim = int(action_dim)
        self.action_horizon = int(action_horizon)
        self.emb_dim = int(emb_dim)
        self.token_dim = int(token_dim)
        self.dino_dim = 0
        self.num_global_tokens = 0
        self.num_hand_tokens = 0
        self.use_vae = bool(use_vae)
        self.vae_sample = False
        self.kl_logvar_min = -8.0
        self.kl_logvar_max = 8.0
        self.action_encoder = ActionEncoderV4(action_dim=action_dim, action_horizon=action_horizon, emb_dim=emb_dim, head_dim=head_dim, depth=encoder_depth, pdropout=0.0, num_global_tokens=0, num_hand_tokens=0)
        self.output_layernorm = nn.LayerNorm(emb_dim)
        self.output_down_proj = nn.Linear(emb_dim, token_dim)
        if self.use_vae:
            self.logvar_head = nn.Linear(token_dim, token_dim)

    @property
    def action_proj(self) -> nn.Module:
        return self.action_encoder.action_proj

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        (_global, time, _hand) = self.action_encoder(actions)
        return self.output_down_proj(self.output_layernorm(time))

class ActlatTokenizer(nn.Module):

    def __init__(self, encoder: nn.Module, recon_decoder: ReconDecoderV4, meta: dict):
        super().__init__()
        self.encoder = encoder
        self.recon_decoder = recon_decoder
        self.meta = dict(meta)
        self.action_dim = int(encoder.action_dim)
        self.action_horizon = int(encoder.action_horizon)
        self.token_dim = int(encoder.token_dim)
        self.dino_dim = int(getattr(encoder, 'dino_dim', 0))
        self.action_only = bool(meta.get('action_only', False))
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    @torch.no_grad()
    def encode(self, actions: torch.Tensor, x0_feat: torch.Tensor | None=None, x1_feat: torch.Tensor | None=None) -> torch.Tensor:
        dtype = self.encoder.action_proj.weight.dtype
        actions = actions.to(dtype=dtype)
        if self.action_only:
            if x0_feat is not None or x1_feat is not None:
                raise ValueError('action-only tokenizer was given DINO features; this would hide a recipe mismatch')
            return self.encoder(actions)
        if x0_feat is None or x1_feat is None:
            raise ValueError('DINO tokenizer encode requires both x0_feat and x1_feat')
        dino_diff = (x1_feat - x0_feat).to(dtype=dtype)
        (_g, t, _h) = self.encoder(actions, dino_diff)
        return t

    @torch.no_grad()
    def logvar(self, actions: torch.Tensor, x0_feat: torch.Tensor | None=None, x1_feat: torch.Tensor | None=None):
        if not getattr(self.encoder, 'use_vae', False):
            return None
        mu = self.encode(actions, x0_feat, x1_feat)
        return self.encoder.logvar_head(mu).clamp(self.encoder.kl_logvar_min, self.encoder.kl_logvar_max)

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        z = z.to(dtype=self.recon_decoder.head.proj.weight.dtype)
        return self.recon_decoder(z)

def sha256_file(path: str | Path, chunk: int=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def load_actlat_tokenizer(checkpoint_path, embodiment_id='shared_prq', device='cpu', head_dim_override=None, decoder_only=False, compute_sha=True, decoder_id=None):
    from safetensors.torch import load_file
    p = Path(checkpoint_path)
    if p.is_dir():
        p = p / 'model.safetensors'
    if not p.is_file():
        raise FileNotFoundError(p)
    raw = load_file(str(p))
    if '_is_v4_multiemb' not in raw:
        raise ValueError('Expected an action-only V4 tokenizer checkpoint.')
    sd = remap_to_single_embodiment(raw, embodiment_id, decoder_id)
    if any((k.startswith('encoder.joint.') for k in sd)):
        raise ValueError('Image-fusion tokenizers are outside this release.')
    (width, action_dim) = sd['encoder.action_encoder.action_proj.weight'].shape
    horizon = sd['encoder.action_encoder.time_pos_emb.posembs'].shape[2]
    token_dim = sd['encoder.output_down_proj.weight'].shape[0]
    head_dim = _resolve_head_dim(width, head_dim_override)
    encoder = ActionOnlyEncoderV4(action_dim, horizon, width, head_dim, _depth(sd, 'encoder.action_encoder.transformer.blocks.', 4), token_dim, '_is_vae' in sd)
    decoder = ReconDecoderV4(action_dim=action_dim, action_horizon=horizon, emb_dim=width, head_dim=head_dim, depth=_depth(sd, 'recon_decoder.transformer.blocks.', 3), pdropout=0.0, decoder_mode='self_attention', num_global_tokens=0, num_hand_tokens=0, token_dim=token_dim)
    encoder.load_state_dict({k[len('encoder.'):]: v for (k, v) in sd.items() if k.startswith('encoder.')}, strict=True)
    decoder.load_state_dict({k[len('recon_decoder.'):]: v for (k, v) in sd.items() if k.startswith('recon_decoder.')}, strict=True)
    meta = dict(tokenizer_sha256=sha256_file(p) if compute_sha else None, embodiment_id=embodiment_id, decoder_id=decoder_id or embodiment_id, horizon=horizon, token_dim=token_dim, action_dim=action_dim, action_only=True, dino_dim=0, vae_sample=False)
    return ActlatTokenizer(encoder, decoder, meta).to(device)
