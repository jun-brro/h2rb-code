# Canonical data contract

No data-specific constants or examples are distributed. All arrays and statistics
are provided locally by the user and excluded by `.gitignore`.

## Tokenizer inputs

`actions.npy`: finite float32 `[T,15]` canonical physical actions, one file per
episode. A local JSON manifest has an `episodes` list with `actions` paths,
`domain` (0 robot, 1 human), and explicit `split` (`train` or `val`). Paths are
resolved relative to the manifest. Training samples all starting indices,
including terminal chunks with repeated final actions. Sampling is proportional
to the number of windows, without source balancing.

`normalization.json`: `{"min": [...], "max": [...]}`, each length 15, computed
coordinate-wise from training data only. Normalize using clipped affine min/max;
policy state normalization uses independently merged source percentiles.

## Policy inputs

Use canonical LeRobot v2 metadata/video/parquet layout with `observation.state`
and `action` already in the shared physical coordinate frame. Default modality
keys are `video.rgb`, `state.vector`, `action.vector`, and
`annotation.human.task_description`; map alternatives through the recipe's
`video_keys`, `state_keys`, and `action_keys`. The metadata `modality.json` must
map those keys to their actual parquet columns/slices. Both source domains use
the same embodiment tag and action ordering. Raw tracker, native robot-joint,
and calibration conversion are performed before this interface.

Geometry labels: `<geometry_root>/ep_XXXXXX.npz` contains `geometry` and `valid`,
both `[T,D]`, with binary coordinate validity. D=24 by default. Labels describe
the observation at the current frame, in the same declared canonical convention
and units. Missing files fail; invalid values must be masked explicitly.
The geometry target is never inserted into observation tokens.

Latents: `<latent_cache>/meta.json` plus `ep_XXXXXX_<identity_sha256>.npy` of `[T,16,64]` float16.
Episode numbering must match LeRobot raw episode indices, including after any
filtering. This first release expects a contiguous zero-based manifest for each
canonical policy root; reindex the prepared dataset and cache together.

Each episode also records a SHA-256 of its canonical float32 action values and
shape. The policy reader checks the raw, ordered LeRobot action columns against
that hash before using a latent target. Changed actions or episode/key ordering
require rebuilding the cache. Older caches without content hashes must be rebuilt
with `scripts/cache_latents.sh`. Direct `LatentCache.read(episode, start, actions)`
calls must supply the full episode's canonical actions.

Rebuilds write files named by tokenizer, normalization, and source identity, then
atomically publish `meta.json` after every episode succeeds. Interrupted rebuilds
leave the previous generation usable, including readers already holding its
metadata. Re-running the same build reuses completed episode files. Older
unreferenced generations remain on disk; remove them only after all readers
using their metadata have stopped.

Do not publish local recipe copies, geometry, canonical calibration, prompts,
statistics, inventories, caches, screenshots, or checkpoints with the code.
