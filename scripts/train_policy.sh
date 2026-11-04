#!/usr/bin/env bash
set -euo pipefail
export RLDX_COG_ADAPTER_ACT=silu
exec torchrun --standalone --nproc_per_node="${NGPUS:-2}" -m h2rb.train_policy "$@"
