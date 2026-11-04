# Validation

2026-11-04: fifteen synthetic tests passed on CPU and two CUDA devices, including
Gloo and NCCL gradient comparisons. Coverage includes split decoder
independence, strict frozen export loading, cache identity/end padding,
constant-coordinate normalization, paper regularizer reductions, masked geometry,
actual A/B switches, train/inference adapter parity, and tokenizer Trainer
checkpoint saving, evaluation and optimizer resume.

Data-specific preflight receipts, source inventories and full training logs are
not distributed. Component checks do not establish whole-dataset equivalence or
a robot transfer success rate.

Full policy training and physical deployment require separate validation; these
component checks do not establish completed training or real-robot performance.

The regression suite also checks fixed-global-batch gradient equivalence across
two distributed ranks, rejects stale or reordered canonical actions, and verifies
that a changed recipe is rejected before model loading or output metadata writes.
Distributed CPU checks use Gloo; the NCCL variant requires two CUDA devices.

Cache rebuild interruption checks cover both a tokenizer change and a source
change after one episode completes. Published files and metadata stay unchanged
on failure, existing readers keep their original generation after a successful
rebuild, and a subsequent build resumes the new generation.
