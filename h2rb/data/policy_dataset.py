"""Canonical LeRobot episodes with explicit latent and geometry sidecars."""
from pathlib import Path
import numpy as np
from rldx.data.dataset.standard_single_step_dataset import StandardSingleStepDataset
from .latent_cache import LatentCache


class PolicyDataset(StandardSingleStepDataset):
    def __init__(self, *args, domain=0, latent_cache=None, geometry_root=None, **kwargs):
        super().__init__(*args, **kwargs)
        if domain not in (0, 1):
            raise ValueError('Source domain must be 0 (robot) or 1 (human).')
        self.is_human = bool(domain)
        self.latent_cache = latent_cache
        self.geometry_root = Path(geometry_root) if geometry_root else None
        self._latent_episode = None
        self._latent_actions = None

    def __getitem__(self, index):
        out = super().__getitem__(index)
        ep_idx, step = self.all_steps[index]
        episode = int(self.episode_loader.episodes_metadata[ep_idx]['episode_index'])
        if self.latent_cache is not None:
            if self._latent_episode != ep_idx:
                keys = self.modality_configs['action'].modality_keys
                self._latent_actions = np.concatenate([
                    np.stack(self._cached_ep_data[f'action.{key}'].to_numpy()) for key in keys
                ], axis=-1).astype(np.float32)
                self._latent_episode = ep_idx
            out['actlat_z'] = self.latent_cache.read(episode, step, self._latent_actions)
        if self.geometry_root is not None:
            p = self.geometry_root / f'ep_{episode:06d}.npz'
            # Missing labels are an input error; invalid coordinates use explicit masks.
            with np.load(p, allow_pickle=False) as data:
                target = np.asarray(data['geometry'][step], dtype=np.float32)
                mask = np.asarray(data['valid'][step], dtype=np.float32)
            if target.ndim != 1 or mask.shape != target.shape:
                raise ValueError('Geometry sidecars must contain [T,D] geometry/valid arrays.')
            out['latal_fingertip'] = target
            out['latal_fingertip_dim_mask'] = mask
            out['latal_fingertip_mask'] = np.asarray([float(np.any(mask))], dtype=np.float32)
        return out
