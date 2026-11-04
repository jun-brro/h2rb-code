#!/usr/bin/env bash
set -euo pipefail
exec torchrun --standalone --nproc_per_node="${NGPUS:-2}" -m h2rb.train_tokenizer "$@"
