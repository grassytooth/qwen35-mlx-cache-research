# Attribution

## Upstream Sources

### Qwen3.5-9B

- Publisher: Qwen
- Repository: https://huggingface.co/Qwen/Qwen3.5-9B
- License: Apache License 2.0

### Qwen3.5-9B-MLX-4bit

- Publisher: MLX Community
- Repository: https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit
- Revision: 938d8919941c6e7efd3c7150eff7fe9d12afa631
- License: Apache License 2.0

## Template Provenance

The original chat template is reproduced from the pinned
MLX Community model revision.

Its SHA256 checksum was independently verified against the
locally cached upstream artifact on 2026-12-12.

## Experimental Modification

The experimental template modifies the historical assistant
message rendering conditional to preserve thinking blocks
when thinking is explicitly disabled.

The experimental template also includes a trailing newline
not present in the original artifact.

The original template remains unchanged. Both template
checksums are recorded in templates/SHA256SUMS.

## Independent Research

This repository contains independent experimental research.
It is not an official release, endorsement, or contribution
from Qwen, MLX Community, Apple, or OpenClaw.

## Publication Artifact Verification

On 2026-12-12, a non-rendering Jinja comment was added to
the experimental template to identify the modification.

### Historical experimental SHA256

864ad861de70c0b3aec0e1f56fcec597ddc10f46862b79537ce27a806f78f1e9

### Published experimental SHA256

06d70b442010721df1b190fbdab23e519ee6eacf796cb01be5faeecbf141f345

Eight rendered-text equivalence comparisons were performed
using combinations of initial and extended conversations,
thinking enabled and disabled, and generation prompts
enabled and disabled.

All eight comparisons produced identical rendered text
before and after the addition of the modification notice.

This verification is limited to the tested inputs.
Historical performance measurements predate the notice.
