"""User-supplied canonical action episodes; no dataset-specific paths or labels."""
from collections import OrderedDict
from pathlib import Path
import hashlib
import json
import numpy as np
from torch.utils.data import Dataset


def action_content_sha256(actions):
    """Hash canonical float32 values and shape, independent of the storage format."""
    values = np.ascontiguousarray(actions, dtype='<f4')
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Source actions must be a finite nonempty [frames,action_dim] array.')
    digest = hashlib.sha256(np.asarray(values.shape, dtype='<i8').tobytes())
    digest.update(memoryview(values).cast('B'))
    return digest.hexdigest()


def load_bounds(path):
    stats = json.loads(Path(path).read_text())
    lo, hi = np.asarray(stats['min'], dtype=np.float64), np.asarray(stats['max'], dtype=np.float64)
    if lo.ndim != 1 or hi.shape != lo.shape or not np.isfinite([lo, hi]).all() or np.any(hi < lo):
        raise ValueError('Normalization requires finite, nondecreasing min/max vectors.')
    return lo, hi


def normalize(actions, lo, hi):
    if actions.shape[-1] != len(lo) or not np.isfinite(actions).all():
        raise ValueError('Action dimensions or finite-value contract violated.')
    active = ~np.isclose(hi, lo)
    values = np.zeros(actions.shape, dtype=np.float64)
    values[..., active] = 2 * (actions[..., active] - lo[active]) / (hi[active] - lo[active]) - 1
    return np.clip(values, -1, 1).astype(np.float32)


def read_manifest(path):
    path = Path(path)
    rows = json.loads(path.read_text())['episodes']
    if not rows:
        raise ValueError('Episode manifest is empty.')
    seen = set()
    for row in rows:
        p = Path(row['actions'])
        row['actions'] = str((path.parent / p).resolve() if not p.is_absolute() else p.resolve())
        if row['actions'] in seen or row['domain'] not in (0, 1) or row.get('split', 'train') not in ('train', 'val'):
            raise ValueError('Episodes must be unique with binary domains and train/val splits.')
        seen.add(row['actions'])
    return rows


class ActionWindows(Dataset):
    def __init__(self, manifest, stats, horizon=16, split='train'):
        self.bounds = load_bounds(stats)
        self.rows = [r for r in read_manifest(manifest) if r.get('split', 'train') == split]
        self.horizon = horizon
        self.ends = []
        self.cache = OrderedDict()
        total = 0
        for row in self.rows:
            x = np.load(row['actions'], mmap_mode='r', allow_pickle=False)
            if x.ndim != 2 or x.shape[-1] != len(self.bounds[0]) or not len(x):
                raise ValueError('Action episodes must be nonempty [frames,action_dim] arrays.')
            total += len(x)
            self.ends.append(total)
        if not total:
            raise ValueError('Requested episode split has no windows.')

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = int(np.searchsorted(self.ends, index, side='right'))
        start = index - (self.ends[episode - 1] if episode else 0)
        row = self.rows[episode]
        path = row['actions']
        if path not in self.cache:
            self.cache[path] = np.load(path, mmap_mode='r', allow_pickle=False)
            if len(self.cache) > 8:
                self.cache.popitem(last=False)
        self.cache.move_to_end(path)
        x = self.cache[path]
        indices = np.minimum(start + np.arange(self.horizon), len(x) - 1)
        return {'actions': normalize(x[indices], *self.bounds), 'domain': np.int64(row['domain'])}
