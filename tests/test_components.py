"""Small scientific-contract checks using synthetic inputs only."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from h2rb.tokenizer.model import ActionTokenizer, latent_regularizer
from h2rb.tokenizer import load_actlat_tokenizer
from h2rb.policy.geometry import ResidualCogAdapter, geometry_loss
from h2rb.cache_latents import build_cache
from h2rb.data.latent_cache import LatentCache
from h2rb.data.actions import ActionWindows, normalize


torch.set_num_threads(1)


class Components(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_split_decoder_export_matches_shared_encoder(self):
        model = ActionTokenizer(horizon=4, width=64, depth=1, token_dim=8)
        x = torch.randn(4, 4, 15)
        initial = model.decoders['human'].state_dict()
        for k, v in model.decoders['robot'].state_dict().items():
            torch.testing.assert_close(v, initial[k], rtol=0, atol=0)
            self.assertNotEqual(v.data_ptr(), initial[k].data_ptr())
        loss = model(x, torch.tensor([0, 0, 1, 1]))['loss']
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(model.encoder.output_down_proj.weight.grad.abs().sum().item(), 0)
        with tempfile.TemporaryDirectory() as root:
            model.save_pretrained(root)
            robot = load_actlat_tokenizer(root)
            human = load_actlat_tokenizer(root, decoder_id='shared_prq__human')
            expected = model.encoder(x)
            torch.testing.assert_close(robot.encode(x), expected, rtol=0, atol=0)
            torch.testing.assert_close(human.encode(x), expected, rtol=0, atol=0)
            torch.testing.assert_close(robot.decode(expected), model.decoders['robot'](expected), rtol=0, atol=0)
            self.assertTrue(all(not p.requires_grad for p in robot.parameters()))

    def test_masked_geometry_and_zero_initial_adapter(self):
        adapter = ResidualCogAdapter(32, 8)
        x = torch.randn(3, 4, 32)
        torch.testing.assert_close(adapter(x), x, rtol=0, atol=0)
        pred = torch.tensor([[2., 5.], [4., 8.]], requires_grad=True)
        target = torch.tensor([[0., float('nan')], [1., 0.]])
        mask = torch.tensor([[1., 0.], [0., 0.]])
        loss = geometry_loss(pred, target, torch.tensor([1., 0.]), mask)
        torch.testing.assert_close(loss, torch.tensor(1.5), atol=3e-6, rtol=0)
        loss.backward()
        torch.testing.assert_close(pred.grad[1], torch.zeros(2))
        with self.assertRaises(ValueError):
            geometry_loss(pred, target, torch.ones(2), torch.ones_like(mask))

    def test_regularizer_matches_paper_reductions(self):
        z = torch.randn(6, 4, 8, requires_grad=True)
        domains = torch.tensor([0, 0, 0, 1, 1, 1])
        h, r = z[3:], z[:3]
        expected = (h.mean(0) - r.mean(0)).square().mean()
        for domain in (h, r):
            v = domain.flatten(0, 1)
            expected = expected + .5 * torch.relu(1.75 - torch.sqrt(v.var(0, unbiased=False) + 1e-4)).square().mean()
            cov = torch.cov(v.T)
            off = cov - torch.diag(cov.diagonal())
            expected = expected + .002 * off.square().sum() / 8
        torch.testing.assert_close(latent_regularizer(z, domains), expected)
        latent_regularizer(z, domains).backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_tokenizer_trainer_saves_evaluates_and_resumes(self):
        from transformers import Trainer, TrainingArguments
        from h2rb.train_tokenizer import ExportTokenizer
        data = [{'actions': torch.randn(4, 15), 'domain': i % 2} for i in range(8)]
        with tempfile.TemporaryDirectory() as tmp:
            def trainer(steps):
                model = ActionTokenizer(horizon=4, width=64, depth=1, token_dim=8)
                args = TrainingArguments(output_dir=tmp, max_steps=steps,
                    per_device_train_batch_size=4, per_device_eval_batch_size=4,
                    save_steps=1, save_total_limit=2, report_to='none', disable_tqdm=True,
                    use_cpu=True, dataloader_pin_memory=False, learning_rate=5e-5,
                    lr_scheduler_type='constant', optim='adamw_torch', seed=42)
                return Trainer(model=model, args=args, train_dataset=data, eval_dataset=data,
                               callbacks=[ExportTokenizer({'min': [-1.] * 15, 'max': [1.] * 15})])
            first = trainer(1)
            first.train()
            self.assertIn('eval_loss', first.evaluate())
            self.assertTrue((Path(tmp) / 'checkpoint-1/tokenizer/model.safetensors').is_file())
            resumed = trainer(2)
            resumed.train(resume_from_checkpoint=str(Path(tmp) / 'checkpoint-1'))
            self.assertEqual(resumed.state.global_step, 2)

    def test_constant_action_coordinates_are_zero_normalized(self):
        actions = np.asarray([[3., 2.], [3., 4.]])
        result = normalize(actions, np.asarray([3., 0.]), np.asarray([3., 4.]))
        np.testing.assert_array_equal(result[:, 0], [0., 0.])
        np.testing.assert_array_equal(result[:, 1], [0., 1.])

    def test_cache_posterior_mean_padding_and_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = ActionTokenizer(horizon=4, width=64, depth=1, token_dim=8)
            model.save_pretrained(root / 'tok')
            actions = np.random.default_rng(7).normal(size=(3, 15)).astype(np.float32)
            np.save(root / 'actions.npy', actions)
            stats = root / 'stats.json'
            stats.write_text(json.dumps(dict(min=[-4.] * 15, max=[4.] * 15)))
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps({'episodes': [{'actions': 'actions.npy', 'domain': 0}]}))
            ds = ActionWindows(manifest, stats, horizon=4)
            self.assertEqual(len(ds), 3)
            np.testing.assert_array_equal(ds[2]['actions'][0], ds[2]['actions'][3])
            build_cache(manifest, stats, root / 'tok', root / 'cache', device='cpu', batch_size=2)
            reader = LatentCache(root / 'cache', root / 'tok/model.safetensors', stats, 4, 8)
            reference = load_actlat_tokenizer(root / 'tok').encode(torch.from_numpy(ds[2]['actions'][None]))[0]
            torch.testing.assert_close(torch.from_numpy(reader.read(0, 2, actions)), reference, atol=.002, rtol=.002)
            ds.cache.clear()
            stats.write_text(json.dumps(dict(min=[-5.] * 15, max=[4.] * 15)))
            with self.assertRaisesRegex(ValueError, 'Stale'):
                LatentCache(root / 'cache', root / 'tok/model.safetensors', stats, 4, 8)


if __name__ == '__main__':
    unittest.main()
