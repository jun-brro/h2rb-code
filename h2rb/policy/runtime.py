"""Decode latent policy outputs with the selected frozen reconstruction branch."""
import torch
from h2rb.data.actions import load_bounds
from h2rb.tokenizer import load_actlat_tokenizer


class LatentActionDecoder:
    def __init__(self, checkpoint, stats, embodiment_id='shared_prq', decoder_id=None, device='cuda'):
        self.tokenizer = load_actlat_tokenizer(checkpoint, embodiment_id, device,
                                               decoder_id=decoder_id)
        lo, hi = load_bounds(stats)
        self.lo = torch.as_tensor(lo, device=device)
        self.hi = torch.as_tensor(hi, device=device)

    @torch.no_grad()
    def __call__(self, latent):
        z = latent.to(self.lo.device)
        if z.ndim != 3 or z.shape[1:] != (self.tokenizer.action_horizon, self.tokenizer.token_dim) or not torch.isfinite(z).all():
            raise ValueError('Expected finite policy latents [B,horizon,token_dim].')
        normalized = self.tokenizer.decode(z).float().clamp(-1, 1)
        return self.lo + .5 * (normalized + 1) * (self.hi - self.lo)
