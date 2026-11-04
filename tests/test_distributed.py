"""Compare distributed regularizer gradients with a fixed global-batch objective."""
from datetime import timedelta
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from h2rb.tokenizer.model import latent_regularizer


class RegularizerProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.full((8,), .7))

    def forward(self, values, domains):
        return latent_regularizer(self.scale * values, domains)


def compare_gradient(rank, rendezvous, backend):
    torch.set_num_threads(1)
    device = torch.device('cuda', rank) if backend == 'nccl' else torch.device('cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    values = torch.arange(8 * 4 * 8, dtype=torch.float32, device=device).reshape(8, 4, 8) / 73
    domains = torch.tensor([0, 0, 1, 1, 0, 0, 1, 1], device=device)
    reference = RegularizerProbe().to(device)
    expected_loss = reference(values, domains)
    expected_loss.backward()
    dist.init_process_group(backend, init_method=Path(rendezvous).as_uri(), rank=rank,
                            world_size=2, timeout=timedelta(seconds=90))
    try:
        model = RegularizerProbe().to(device)
        model = DistributedDataParallel(model, device_ids=[rank] if device.type == 'cuda' else None)
        loss = model(values[rank * 4:(rank + 1) * 4], domains[rank * 4:(rank + 1) * 4])
        loss.backward()
        torch.testing.assert_close(loss, expected_loss, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(model.module.scale.grad, reference.scale.grad, rtol=1e-5, atol=1e-6)
    finally:
        dist.destroy_process_group()


class DistributedRegularizer(unittest.TestCase):
    def run_comparison(self, backend):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(compare_gradient, args=(str(Path(tmp) / 'store'), backend), nprocs=2, join=True)

    @unittest.skipUnless(dist.is_gloo_available(), 'Gloo is unavailable')
    def test_gloo_gradient_matches_global_batch(self):
        self.run_comparison('gloo')

    @unittest.skipUnless(dist.is_nccl_available() and torch.cuda.device_count() >= 2, 'Two CUDA devices required')
    def test_nccl_gradient_matches_global_batch(self):
        self.run_comparison('nccl')


if __name__ == '__main__':
    unittest.main()
