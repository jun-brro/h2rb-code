#!/usr/bin/env bash
set -euo pipefail
exec python -m h2rb.cache_latents "$@"
