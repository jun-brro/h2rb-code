"""Regression checks for cache provenance and non-destructive recipe rejection."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from h2rb.cache_latents import build_cache
from h2rb.data.actions import action_content_sha256
from h2rb.data.latent_cache import LatentCache
from h2rb.data.policy_dataset import PolicyDataset
from h2rb.tokenizer import load_actlat_tokenizer
from h2rb.tokenizer.model import ActionTokenizer
from h2rb import train_policy
from h2rb import train_tokenizer
from h2rb.tokenizer.loader import sha256_file
from rldx.data.embodiment_tags import EmbodimentTag


class Reproducibility(unittest.TestCase):
    def test_legacy_tokenizer_recipe_rejected_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, stats = root / 'manifest.json', root / 'stats.json'
            manifest.write_text('{}')
            stats.write_text('{}')
            legacy = dict(manifest_sha256=sha256_file(manifest), stats_sha256=sha256_file(stats),
                          steps=100000, batch_size=256, reg_weight=.03, seed=42)
            contract = root / 'training_contract.json'
            contract.write_text(json.dumps(legacy))
            before = contract.read_bytes()
            command = ['train_tokenizer', '--manifest', str(manifest), '--stats', str(stats), '--output', str(root)]
            with patch('sys.argv', command), patch.object(train_tokenizer, 'ActionWindows') as dataset:
                with self.assertRaisesRegex(ValueError, 'Resume data/recipe changed'):
                    train_tokenizer.main()
                dataset.assert_not_called()
            self.assertEqual(before, contract.read_bytes())

    def test_cache_rejects_changed_actions_and_episode_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ActionTokenizer(horizon=4, width=64, depth=1, token_dim=8).save_pretrained(root / 'tok')
            first = np.zeros((4, 15), dtype=np.float32)
            second = np.ones((4, 15), dtype=np.float32)
            for index, actions in enumerate((first, second)):
                np.save(root / f'{index}.npy', actions)
            (root / 'manifest.json').write_text(json.dumps({'episodes': [
                {'actions': f'{i}.npy', 'domain': i} for i in range(2)]}))
            stats = root / 'stats.json'
            stats.write_text(json.dumps({'min': [-1.] * 15, 'max': [1.] * 15}))
            build_cache(root / 'manifest.json', stats, root / 'tok', root / 'cache', device='cpu')
            reader = LatentCache(root / 'cache', root / 'tok/model.safetensors', stats, 4, 8)
            self.assertEqual(reader.read(0, 0, first).shape, (4, 8))
            self.assertEqual(action_content_sha256(first), action_content_sha256(first.astype('>f8')))
            for episode, actions in ((0, second), (1, first), (0, first[:-1])):
                with self.subTest(episode=episode, shape=actions.shape), self.assertRaisesRegex(ValueError, 'Stale'):
                    reader.read(episode, 0, actions)
            first[0, 0] = .5
            with self.assertRaisesRegex(ValueError, 'Stale'):
                reader.read(0, 0, first)
            np.save(root / '0.npy', first)
            build_cache(root / 'manifest.json', stats, root / 'tok', root / 'cache', device='cpu')
            rebuilt = LatentCache(root / 'cache', root / 'tok/model.safetensors', stats, 4, 8)
            self.assertEqual(rebuilt.read(0, 0, first).shape, (4, 8))
            meta = root / 'cache/meta.json'
            data = json.loads(meta.read_text())
            del data['episodes']['0']['action_content_sha256']
            meta.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'rebuild'):
                LatentCache(root / 'cache', root / 'tok/model.safetensors', stats, 4, 8)

    def test_interrupted_rebuild_preserves_published_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            actions = np.zeros((4, 15), dtype=np.float32)
            for i in range(2):
                np.save(root / f'{i}.npy', actions + i * .1)
                torch.manual_seed(i)
                ActionTokenizer(horizon=4, width=64, depth=1, token_dim=8).save_pretrained(root / f'tok{i}')
            manifest, stats, cache = root / 'manifest.json', root / 'stats.json', root / 'cache'
            manifest.write_text(json.dumps({'episodes': [
                {'actions': f'{i}.npy', 'domain': i} for i in range(2)]}))
            stats.write_text(json.dumps({'min': [-1.] * 15, 'max': [1.] * 15}))
            for change in ('tokenizer', 'actions'):
                with self.subTest(change=change):
                    np.save(root / '0.npy', actions)
                    build_cache(manifest, stats, root / 'tok0', cache, device='cpu')
                    reader = LatentCache(cache, root / 'tok0/model.safetensors', stats, 4, 8)
                    old = reader.read(0, 0, actions)
                    before = {p: p.read_bytes() for p in cache.iterdir() if p.is_file()}
                    target = root / ('tok1' if change == 'tokenizer' else 'tok0')
                    changed = actions if change == 'tokenizer' else actions + .25
                    np.save(root / '0.npy', changed)
                    tok = load_actlat_tokenizer(target, device='cpu')
                    encode = tok.encode
                    calls = 0

                    def interrupt(batch):
                        nonlocal calls
                        calls += 1
                        if calls == 2:
                            raise RuntimeError('simulated interruption')
                        return encode(batch)

                    # Both episodes must be rebuilt to interrupt after the first replacement.
                    if change == 'actions':
                        np.save(root / '1.npy', actions + .35)
                    with patch('h2rb.cache_latents.load_actlat_tokenizer', return_value=tok), \
                            patch.object(tok, 'encode', side_effect=interrupt):
                        with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                            build_cache(manifest, stats, target, cache, device='cpu')
                    self.assertEqual(before, {p: p.read_bytes() for p in before})
                    np.testing.assert_array_equal(reader.read(0, 0, actions), old)
                    reopened = LatentCache(cache, root / 'tok0/model.safetensors', stats, 4, 8)
                    np.testing.assert_array_equal(reopened.read(0, 0, actions), old)
                    build_cache(manifest, stats, target, cache, device='cpu')
                    rebuilt = LatentCache(cache, target / 'model.safetensors', stats, 4, 8)
                    self.assertFalse(np.array_equal(rebuilt.read(0, 0, changed), old))
                    np.testing.assert_array_equal(reader.read(0, 0, actions), old)
                    np.save(root / '1.npy', actions + .1)

    def test_policy_dataset_checks_canonical_parquet_actions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = root / 'data/meta'
            meta.mkdir(parents=True)
            actions = np.arange(6 * 15, dtype=np.float32).reshape(6, 15) / 100
            np.save(root / 'actions.npy', actions)
            ActionTokenizer(horizon=4, width=64, depth=1, token_dim=8).save_pretrained(root / 'tok')
            stats = root / 'stats.json'
            stats.write_text(json.dumps({'min': [-1.] * 15, 'max': [1.] * 15}))
            (root / 'manifest.json').write_text(json.dumps({'episodes': [{'actions': 'actions.npy', 'domain': 0}]}))
            build_cache(root / 'manifest.json', stats, root / 'tok', root / 'cache', device='cpu')
            (meta / 'info.json').write_text(json.dumps({'data_path': 'episode_{episode_index}.parquet', 'chunks_size': 1000}))
            (meta / 'episodes.jsonl').write_text(json.dumps({'episode_index': 0, 'length': 6, 'tasks': ['Synthetic instruction']}) + '\n')
            (meta / 'tasks.jsonl').write_text(json.dumps({'task_index': 0, 'task': 'Synthetic instruction'}) + '\n')
            (meta / 'modality.json').write_text(json.dumps({
                'state': {'vector': {'start': 0, 'end': 15}},
                'action': {'first': {'start': 0, 'end': 3}, 'rest': {'start': 3, 'end': 15}}}))
            (meta / 'stats.json').write_text('{}')
            parquet = root / 'data/episode_0.parquet'
            def write_actions(values):
                pd.DataFrame({'observation.state': list(values), 'action': list(values)}).to_parquet(parquet)
            def dataset(keys):
                modalities = train_policy.make_modalities({'action_keys': keys}, 4)
                modalities.pop('video')
                modalities['language'].modality_keys = ['task']
                cache = LatentCache(root / 'cache', root / 'tok/model.safetensors', stats, 4, 8)
                data = PolicyDataset(dataset_path=root / 'data', modality_configs=modalities,
                    embodiment_tag=EmbodimentTag('general_embodiment'), latent_cache=cache)
                data.set_processor(lambda messages: {})
                return data
            write_actions(actions)
            self.assertEqual(dataset(['first', 'rest'])[0]['actlat_z'].shape, (4, 8))
            with self.assertRaisesRegex(ValueError, 'Stale'):
                dataset(['rest', 'first'])[0]
            write_actions(actions + .1)
            with self.assertRaisesRegex(ValueError, 'Stale'):
                dataset(['first', 'rest'])[0]

    def test_changed_recipe_rejected_before_loading_or_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / 'run'
            output.mkdir()
            recipe = {'base_model': 'unused', 'datasets': [], 'seed': 42}
            path = root / 'recipe.json'
            path.write_text(json.dumps(recipe))
            contract = dict(recipe, alignment='on', latent_actions='on', steps=30000, batch_size=64)
            (output / 'resolved_recipe.json').write_text(json.dumps(contract))
            (output / 'config.json').write_text('{"h2rb_geometry_weight":0.2}')
            (output / 'processor').mkdir()
            (output / 'processor/statistics.json').write_text('{"original":true}')
            before = {str(p.relative_to(output)): p.read_bytes() for p in output.rglob('*') if p.is_file()}
            command = ['train_policy', '--recipe', str(path), '--output', str(output), '--alignment', 'off']
            with patch('sys.argv', command), patch.object(train_policy, 'resolve_checkpoint') as load, \
                    patch.object(train_policy, 'CanonicalPipeline') as pipeline:
                with self.assertRaisesRegex(ValueError, 'Resume recipe changed'):
                    train_policy.main()
                load.assert_not_called()
                pipeline.assert_not_called()
            after = {str(p.relative_to(output)): p.read_bytes() for p in output.rglob('*') if p.is_file()}
            self.assertEqual(before, after)


if __name__ == '__main__':
    unittest.main()
