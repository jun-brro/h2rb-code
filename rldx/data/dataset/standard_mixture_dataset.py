# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This file has been modified from the original NVIDIA Isaac GR00T N1.7.
# Original source: https://github.com/NVIDIA/Isaac-GR00T

import hashlib
import json

import numpy as np
from torch.utils.data import Dataset, DistributedSampler

from rldx.data.dataset.sharded_mixture_dataset import merge_statistics
from rldx.data.dataset.standard_single_step_dataset import StandardSingleStepDataset
from rldx.data.interfaces import BaseProcessor


class DomainStratifiedDistributedSampler(DistributedSampler):
    """Deterministically make every rank-local microbatch 50:50 Human/Robot.

    The mixture has already fixed dataset/task quotas in ``_all_steps``. This sampler
    only changes their order. Each domain is shuffled independently per epoch, padded
    by the minimum number of repeated indices needed to form complete distributed
    batches, partitioned across ranks, and then interleaved within each local batch.
    """

    def __init__(
        self,
        dataset: "StandardMixtureDataset",
        batch_size: int,
        num_replicas: int | None = None,
        rank: int | None = None,
        seed: int = 0,
    ) -> None:
        if batch_size < 2 or batch_size % 2:
            raise ValueError(f"batch_size must be even and >= 2, got {batch_size}")
        if dataset.sampling_mode != "deterministic_full_cycle_matched":
            raise ValueError(
                "domain-stratified batches require deterministic_full_cycle_matched"
            )
        super().__init__(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=True,
            seed=seed,
            drop_last=False,
        )
        self.batch_size = int(batch_size)
        self.half_batch = self.batch_size // 2
        self._robot_indices, self._human_indices = dataset.get_domain_indices()
        if not self._robot_indices or not self._human_indices:
            raise ValueError("domain-stratified batches require both Robot and Human rows")
        if len(self._robot_indices) != len(self._human_indices):
            raise ValueError(
                "domain-stratified treatment preserves a 50:50 exposure manifest; got "
                f"robot={len(self._robot_indices)}, human={len(self._human_indices)}"
            )

        distributed_domain_batch = self.num_replicas * self.half_batch
        domain_batches = (
            len(self._robot_indices) + distributed_domain_batch - 1
        ) // distributed_domain_batch
        self._padded_domain_size = domain_batches * distributed_domain_batch
        self.num_samples = 2 * self._padded_domain_size // self.num_replicas
        self.total_size = self.num_samples * self.num_replicas

    def _shuffle_and_pad(self, indices: list[int], salt: int) -> list[int]:
        if self.shuffle:
            rng = np.random.default_rng(
                np.random.SeedSequence([self.seed, self.epoch, salt])
            )
            ordered = [indices[i] for i in rng.permutation(len(indices))]
        else:
            ordered = list(indices)
        padding = self._padded_domain_size - len(ordered)
        if padding:
            repeats = (padding + len(ordered) - 1) // len(ordered)
            ordered.extend((ordered * repeats)[:padding])
        return ordered

    def __iter__(self):
        robot = self._shuffle_and_pad(self._robot_indices, salt=0)
        human = self._shuffle_and_pad(self._human_indices, salt=1)
        distributed_domain_batch = self.num_replicas * self.half_batch
        local_steps: list[int] = []
        for batch_idx, start in enumerate(
            range(0, self._padded_domain_size, distributed_domain_batch)
        ):
            rank_start = start + self.rank * self.half_batch
            batch = (
                robot[rank_start : rank_start + self.half_batch]
                + human[rank_start : rank_start + self.half_batch]
            )
            rng = np.random.default_rng(
                np.random.SeedSequence([self.seed, self.epoch, 2, batch_idx, self.rank])
            )
            local_steps.extend(batch[i] for i in rng.permutation(self.batch_size))
        if len(local_steps) != self.num_samples:
            raise RuntimeError(
                f"stratified sampler length mismatch: {len(local_steps)} != {self.num_samples}"
            )
        return iter(local_steps)


class StandardMixtureDataset(Dataset):
    """
    Map-style dataset that combines multiple StandardSingleStepDatasets.

    Unlike ShardedMixtureDataset (which is IterableDataset), this is a plain
    torch.utils.data.Dataset. Shuffling and distributed sampling are handled
    externally by the DataLoader / DistributedSampler in RLDXTrainer.

    The internal _all_steps list is sorted by (dataset_idx, episode_idx) for
    cache locality — each DataLoader worker receives a contiguous slice of
    indices, so consecutive accesses tend to come from the same episode.

    Args:
        datasets: List of StandardSingleStepDataset instances to combine
        weights: Mixing weights for each dataset (will be normalised)
        processor: Data processor applied to all datasets
        seed: Random seed used for weighted over/under-sampling at construction
        override_pretraining_statistics: Whether to override pretraining statistics
    """

    def __init__(
        self,
        datasets: list[StandardSingleStepDataset],
        weights: list[float],
        processor: BaseProcessor,
        seed: int = 42,
        override_pretraining_statistics: bool = False,
        sampling_mode: str = "random_replacement",
        batch_stratified: bool = False,
    ):
        self.datasets = datasets
        self.weights = weights
        self.seed = seed
        self.processor = processor
        self.override_pretraining_statistics = override_pretraining_statistics
        self.sampling_mode = sampling_mode
        self.domain_stratified_batches = bool(batch_stratified)
        if sampling_mode not in (
            "random_replacement",
            "deterministic_full_cycle",
            "deterministic_full_cycle_matched",
        ):
            raise ValueError(
                "sampling_mode must be random_replacement, "
                "deterministic_full_cycle, "
                "or deterministic_full_cycle_matched "
                f"(got {sampling_mode!r})"
            )
        self.resume_preserves_manifest = sampling_mode != "random_replacement"
        if self.domain_stratified_batches and not self.resume_preserves_manifest:
            raise ValueError(
                "batch_stratified requires deterministic_full_cycle_matched sampling"
            )
        self._sampling_manifest: dict = {}

        # Merge statistics across embodiments and set processor on each sub-dataset
        self.merge_statistics()

        # Build weighted, sorted step list
        self._all_steps: list[tuple[int, int]] = self._build_step_list(seed)

    # ------------------------------------------------------------------
    # Statistics + processor wiring
    # ------------------------------------------------------------------

    def merge_statistics(self) -> None:
        """Merge per-embodiment statistics and configure the processor."""
        all_stats_by_emb: dict[str, list] = {}
        weights_by_emb: dict[str, list[float]] = {}
        def _add(emb: str, stats: dict, w: float) -> None:
            all_stats_by_emb.setdefault(emb, []).append(stats)
            weights_by_emb.setdefault(emb, []).append(w)

        for ds, w in zip(self.datasets, self.weights):
            emb = getattr(ds, "embodiment_tag", None)
            if emb is None:
                continue
            _add(emb.value, ds.get_dataset_statistics(), w)
            # A dataset may serve MORE than one embodiment — the GR-1 dual-emission path emits
            # the same frame under the shared {p,r,q} tag and under the original raw recipe's
            # tag, and the raw stream must be normalized by the raw recipe's own statistics.
            # Without this hook the processor has no entry for that tag and raises KeyError on
            # the first raw batch (or, worse, inherits a pretrain entry for a different space).
            extra = getattr(ds, "extra_embodiment_statistics", None)
            if callable(extra):
                for emb2, stats2 in extra().items():
                    _add(emb2, stats2, w)

        stats_by_emb: dict[str, dict] = {}
        for emb, stats_list in all_stats_by_emb.items():
            stats_by_emb[emb] = {}
            # Collect all modality keys present across datasets (state, action, tactile, torque, etc.)
            all_modalities = set()
            for s in stats_list:
                all_modalities.update(s.keys())
            for modality in all_modalities:
                if modality in stats_list[0]:
                    modality_stats = [s[modality] for s in stats_list if modality in s]
                    stats_by_emb[emb][modality] = merge_statistics(
                        per_dataset_stats=modality_stats,
                        dataset_sampling_weights=[
                            w for w, s in zip(weights_by_emb[emb], stats_list) if modality in s
                        ],
                        is_relative_stats=(modality == "relative_action"),
                    )

        self.global_stats = stats_by_emb
        self.processor.set_statistics(
            self.global_stats, override=self.override_pretraining_statistics
        )
        for ds in self.datasets:
            ds.set_processor(self.processor)

    def get_dataset_statistics(self) -> dict:
        return self.global_stats

    # ------------------------------------------------------------------
    # Step-list construction
    # ------------------------------------------------------------------

    def _build_step_list(self, seed: int) -> list[tuple[int, int]]:
        """
        Build a flat weighted list of (dataset_idx, local_step_idx) pairs,
        sorted by (dataset_idx, episode_idx) for cache locality.

        Weights are applied by over- or under-sampling each dataset:
          total = max(len(ds) / w  for each normalised weight w)
          target_n[i] = round(total * normalised_weights[i])
        """
        weights = np.array(self.weights, dtype=float)
        normalized_weights = weights / weights.sum()

        if self.sampling_mode.startswith("deterministic_full_cycle"):
            return self._build_full_cycle_step_list(seed, normalized_weights)

        rng = np.random.default_rng(seed)

        total = int(max(len(ds) / w for ds, w in zip(self.datasets, normalized_weights)))

        all_steps: list[tuple[int, int]] = []
        for ds_idx, (ds, w) in enumerate(zip(self.datasets, normalized_weights)):
            target_n = max(1, round(total * w))
            ds_len = len(ds)
            if target_n <= ds_len:
                chosen = rng.choice(ds_len, size=target_n, replace=False)
            else:
                chosen = rng.choice(ds_len, size=target_n, replace=True)
            all_steps.extend((ds_idx, int(i)) for i in chosen)

        # Sort by (ds_idx, ep_idx) for cache locality
        def _sort_key(item: tuple[int, int]) -> tuple[int, int]:
            ds_idx, local_idx = item
            ep_idx, _ = self.datasets[ds_idx].all_steps[local_idx]
            return (ds_idx, ep_idx)

        all_steps.sort(key=_sort_key)

        print(
            f"StandardMixtureDataset: {len(all_steps)} steps from {len(self.datasets)} dataset(s)"
        )
        return all_steps

    def _build_full_cycle_step_list(
        self,
        seed: int,
        normalized_weights: np.ndarray,
    ) -> list[tuple[int, int]]:
        """Match legacy quotas but replace replacement draws with full cycles.

        Dataset weights, epoch length and per-stream draw counts remain identical to
        the historical path. Only multiplicity/coverage changes.
        """
        robot_indices = [
            i for i, ds in enumerate(self.datasets) if not bool(getattr(ds, "is_human", False))
        ]
        human_indices = [i for i in range(len(self.datasets)) if i not in robot_indices]
        # The quota/cycle arithmetic below is domain-agnostic: it reads only each
        # stream's weight and length. Only the "_matched" variant promises a
        # Robot+Human mixture, so only it demands one. An all-Robot ceiling run
        # uses the unmatched name and gets an identical per-stream full cycle.
        if self.sampling_mode.endswith("_matched") and (
            not robot_indices or not human_indices
        ):
            raise ValueError(
                f"{self.sampling_mode} requires a Robot+Human mixture; "
                f"got robot={robot_indices}, human={human_indices}"
            )
        if not self.datasets:
            raise ValueError(f"{self.sampling_mode} received no dataset specs")
        empty = [i for i, ds in enumerate(self.datasets) if len(ds) == 0]
        if empty:
            raise ValueError(
                f"{self.sampling_mode} received empty dataset spec(s): {empty}"
            )

        # Byte-for-byte equivalent quota arithmetic to the legacy path above.
        total = int(
            max(
                len(ds) / weight
                for ds, weight in zip(self.datasets, normalized_weights)
            )
        )
        targets = np.asarray(
            [max(1, round(total * weight)) for weight in normalized_weights],
            dtype=np.int64,
        )
        too_long = {
            i: {"available": len(ds), "quota": int(targets[i])}
            for i, ds in enumerate(self.datasets)
            if int(targets[i]) < len(ds)
        }
        if too_long:
            raise ValueError(
                f"{self.sampling_mode} cannot provide full coverage at the configured "
                f"quota; increase that stream's weight: {too_long}"
            )

        all_steps: list[tuple[int, int]] = []
        datasets_manifest: list[dict] = []
        for ds_idx, (ds, target_n) in enumerate(zip(self.datasets, targets)):
            ds_len = len(ds)
            cycles, residual = divmod(int(target_n), ds_len)
            chosen = np.tile(np.arange(ds_len, dtype=np.int64), cycles)
            if residual:
                # A per-dataset stream keeps Robot choices invariant to the number/order of
                # Human task specs that follow them.
                rng = np.random.default_rng(np.random.SeedSequence([seed, ds_idx]))
                chosen = np.concatenate((chosen, rng.permutation(ds_len)[:residual]))
            all_steps.extend((ds_idx, int(i)) for i in chosen)
            task_filter = getattr(ds, "task_filter", None)
            datasets_manifest.append(
                {
                    "dataset_index": ds_idx,
                    "dataset_path": str(getattr(ds, "dataset_path", "")),
                    "domain": "human" if bool(getattr(ds, "is_human", False)) else "robot",
                    "task_filter": list(task_filter) if task_filter else None,
                    "available": ds_len,
                    "quota": int(target_n),
                    "multiplicity_min": cycles,
                    "multiplicity_max": cycles + int(residual > 0),
                }
            )

        def _sort_key(item: tuple[int, int]) -> tuple[int, int, int]:
            ds_idx, local_idx = item
            ep_idx, step_idx = self.datasets[ds_idx].all_steps[local_idx]
            return (ds_idx, ep_idx, step_idx)

        all_steps.sort(key=_sort_key)
        payload = {
            "version": 1,
            "sampling_mode": self.sampling_mode,
            "seed": int(seed),
            "epoch_steps": len(all_steps),
            "robot_epoch_steps": sum(
                row["quota"] for row in datasets_manifest if row["domain"] == "robot"
            ),
            "human_epoch_steps": sum(
                row["quota"] for row in datasets_manifest if row["domain"] == "human"
            ),
            "normalized_weights": normalized_weights.tolist(),
            "datasets": datasets_manifest,
        }
        # Preserve the baseline manifest byte-for-byte when the treatment is off. This
        # matters for N/A jobs already running while a later AB array cell starts.
        if self.domain_stratified_batches:
            payload["domain_stratified_batches"] = True
        digest = hashlib.sha256()
        digest.update(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())
        digest.update(np.asarray(all_steps, dtype=np.int64).tobytes())
        payload["manifest_sha256"] = digest.hexdigest()
        self._sampling_manifest = payload
        print(
            "StandardMixtureDataset: deterministic legacy-quota-matched full coverage "
            f"({len(all_steps)} steps, manifest={payload['manifest_sha256'][:12]})"
        )
        return all_steps

    def get_sampling_manifest(self) -> dict:
        """Return a JSON-serializable copy of the deterministic sampling ledger."""
        return json.loads(json.dumps(self._sampling_manifest))

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._all_steps)

    def __getitem__(self, idx: int) -> dict:
        ds_idx, local_step_idx = self._all_steps[idx]
        return self.datasets[ds_idx][local_step_idx]

    def get_domain_indices(self) -> tuple[list[int], list[int]]:
        """Return mixture indices grouped by source domain without changing quotas."""
        robot: list[int] = []
        human: list[int] = []
        for mixture_idx, (dataset_idx, _) in enumerate(self._all_steps):
            target = (
                human
                if bool(getattr(self.datasets[dataset_idx], "is_human", False))
                else robot
            )
            target.append(mixture_idx)
        return robot, human

    # ------------------------------------------------------------------
    # reset_seed: called by RLDXTrainer on checkpoint resume
    # ------------------------------------------------------------------

    def reset_seed(self, seed: int) -> None:
        """Rebuild the step list with a new seed (called on checkpoint resume)."""
        self.seed = seed
        self._all_steps = self._build_step_list(seed)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
