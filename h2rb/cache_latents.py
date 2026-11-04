"""Cache deterministic action-only posterior means, with end-repeat padding."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import numpy as np
import torch
from h2rb.data.actions import read_manifest, load_bounds, normalize, action_content_sha256
from h2rb.tokenizer import load_actlat_tokenizer
from h2rb.tokenizer.loader import sha256_file


def build_cache(manifest, stats, tokenizer, output, device='cuda', batch_size=128,
                embodiment_id='shared_prq'):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(manifest)
    tok = load_actlat_tokenizer(tokenizer, embodiment_id, device)
    lo, hi = load_bounds(stats)
    identity = dict(tok.meta, stats_sha256=sha256_file(stats), episodes={})
    # shortcut: episode IDs are contiguous; add explicit IDs for sparse prepared roots.
    for ep, row in enumerate(rows):
        x = np.load(row['actions'], mmap_mode='r', allow_pickle=False)
        source_sha = sha256_file(row['actions'])
        content_sha = action_content_sha256(x)
        expected = dict(action_sha256=source_sha, action_content_sha256=content_sha,
                        tokenizer_sha256=tok.meta['tokenizer_sha256'],
                        stats_sha256=identity['stats_sha256'], length=len(x),
                        horizon=tok.action_horizon, token_dim=tok.token_dim)
        # Published metadata must keep pointing to immutable files during a rebuild.
        generation = hashlib.sha256(json.dumps(dict(tok.meta, **expected), sort_keys=True).encode()).hexdigest()
        dest = output / f'ep_{ep:06d}_{generation}.npy'
        receipt = dest.with_suffix('.json')
        if receipt.exists() and dest.exists() and json.loads(receipt.read_text()) == expected:
            cached = np.load(dest, mmap_mode='r', allow_pickle=False)
            if cached.shape != (len(x), tok.action_horizon, tok.token_dim) or not np.isfinite(cached).all():
                raise ValueError('Previously completed cache is corrupt.')
        else:
            tmp = dest.with_suffix('.tmp.npy')
            cache = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float16,
                                              shape=(len(x), tok.action_horizon, tok.token_dim))
            for start in range(0, len(x), batch_size):
                indices = np.minimum(np.arange(start, min(start + batch_size, len(x)))[:, None]
                                     + np.arange(tok.action_horizon)[None], len(x) - 1)
                batch = torch.from_numpy(normalize(x[indices], lo, hi)).to(device)
                z = tok.encode(batch).float().cpu().numpy()
                if not np.isfinite(z).all() or np.abs(z).max() > np.finfo(np.float16).max:
                    raise ValueError('Latent cannot be represented by a finite float16 cache.')
                cache[start:start + len(z)] = z.astype(np.float16)
            cache.flush()
            del cache
            os.replace(tmp, dest)
            receipt_tmp = receipt.with_suffix('.tmp.json')
            receipt_tmp.write_text(json.dumps(expected, indent=2))
            os.replace(receipt_tmp, receipt)
        identity['episodes'][str(ep)] = dict(file=dest.name, length=len(x), action_sha256=source_sha,
                                             action_content_sha256=content_sha)
    temp = output / 'meta.tmp.json'
    temp.write_text(json.dumps(identity, indent=2))
    os.replace(temp, output / 'meta.json')
    return identity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'stats', 'tokenizer', 'output'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--embodiment-id', default='shared_prq')
    args = p.parse_args()
    if args.batch_size <= 0:
        p.error('batch-size must be positive')
    build_cache(**vars(args))


if __name__ == '__main__':
    main()
