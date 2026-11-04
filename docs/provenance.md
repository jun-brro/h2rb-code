# Code provenance and scope

The `rldx/` runtime is vendored from the public repository
https://github.com/RLWRLD/RLDX-1 at commit
`cf67c31f7f168ebbca6d06e8c3c23914cb94435c` (retrieved 2026-11-03).
Additional runtime components originate from
[NVIDIA Isaac GR00T N1.7](https://github.com/NVIDIA/Isaac-GR00T).
The upstream [RLDX-1 repository](https://github.com/RLWRLD/RLDX-1) and the GR00T
repository are the codebase foundations; this release uses the RLDX-1-IMG policy
backbone. Original Apache-2.0 notices are retained. H2RB configuration fields are
added to preserve alignment/latent settings in checkpoint snapshots.

The action-only V4 temporal blocks, strict tokenizer weight remapping, residual
adapter and deterministic mixture implementation are extracted from the research
implementation. The tokenizer architecture is preserved while image-fusion and
unrelated experimental paths are excluded. Tokenizer training and caching have
standalone entrypoints; the policy extension uses the public RLDX action expert.

This clean repository starts a new Git history. It includes no private research
history, data annotations, task inventories, source statistics, calibration,
images, model parameters, organization credentials, or cluster configuration.
The research data adapters and reproduction receipts stay outside this tree.
