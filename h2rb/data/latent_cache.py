"""Cache identity binds targets to weights, normalization, and source actions."""
from pathlib import Path
import json
import numpy as np
from h2rb.tokenizer.loader import sha256_file
from .actions import action_content_sha256


class LatentCache:
    def __init__(self, root, tokenizer, stats, horizon, token_dim):
        self.root = Path(root)
        self.meta = json.loads((self.root / 'meta.json').read_text())
        expected = dict(tokenizer_sha256=sha256_file(tokenizer), stats_sha256=sha256_file(stats),
                        horizon=horizon, token_dim=token_dim, vae_sample=False)
        for key, value in expected.items():
            if self.meta.get(key) != value:
                raise ValueError(f'Stale latent cache: {key}.')
        if any('action_content_sha256' not in row for row in self.meta['episodes'].values()):
            raise ValueError('Stale latent cache: rebuild with source action content hashes.')
        self.shape = (horizon, token_dim)

    def read(self, episode, start, actions):
        row = self.meta['episodes'][str(episode)]
        if (np.shape(actions) != (row['length'], self.meta['action_dim']) or
                action_content_sha256(actions) != row['action_content_sha256']):
            raise ValueError('Stale latent cache: source actions or episode mapping changed.')
        x = np.load(self.root / row['file'], mmap_mode='r', allow_pickle=False)
        if x.shape != (row['length'], *self.shape) or x.dtype != np.float16:
            raise ValueError('Latent cache shape/dtype contract violated.')
        if not 0 <= start < len(x):
            raise IndexError(start)
        z = np.array(x[start], dtype=np.float32)
        if not np.isfinite(z).all():
            raise ValueError('Cached latent contains nonfinite values.')
        return z
