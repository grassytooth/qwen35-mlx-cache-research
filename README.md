# Qwen3.5 MLX Prompt Cache Research

Independent experimental research into chat template consistency, prompt cache utilization, and conversational inference performance on Apple Silicon.

## Overview

This project investigates a chat template inconsistency that reduces cross-turn prompt cache reuse when running Qwen3.5 with thinking disabled.

Through token-level analysis, controlled API experiments, and real-world agent integration testing, a single-line modification to the Jinja chat template demonstrated substantial reductions in redundant prompt processing.

The objective is to improve inference efficiency without changing model weights, quantization, hardware resources, or inference engine source code.

## Key Findings

| Experiment | Original | Modified | Reduction |
|---|---:|---:|---:|
| Conversational prefill tokens | 87 | 22 | 74.71% |
| Cross-turn tool-calling prefill tokens | 216 | 28 | 87.04% |
| OpenClaw cumulative prefill duration | 136.301 s | 29.063 s | 78.68% |
| OpenClaw warm-cache prefill duration | 111.948 s | 4.845 s | 95.67% |

All five OpenClaw functional test tasks completed successfully under both configurations.

OpenClaw measurements exclude an identified background heartbeat request, which is accounted for separately in the detailed research documentation.

These results represent reductions in prefill workload and processing duration, not overall inference latency or improvements in model intelligence.

## Test Environment

| Component | Specification |
|---|---|
| Hardware | Apple MacBook Air M4 |
| Unified memory | 16 GB |
| Model | mlx-community/Qwen3.5-9B-MLX-4bit |
| MLX | 0.32.3 |
| MLX-LM | 0.32.0 |
| Python | 3.14.6 |
| OpenClaw | 2026.9.7 |
| Model revision | `938d8919941c6e7efd3c7150eff7fe9d12afa631` |
| Thinking | Disabled |
| Prefill step size | 1024 |
| Configured prompt cache budget | 256 MiB |

## Problem Statement

When thinking is disabled, the original chat template inserts an empty thinking block into the assistant generation prompt.

When a subsequent user message is introduced, the template removes thinking blocks from historical assistant messages.

This changes the serialized token sequence and can invalidate otherwise reusable cached inference state.

## Proposed Modification

Original conditional:

```jinja2
{%- if loop.index0 > ns.last_query_index %}
```

Experimental conditional:

```jinja2
{%- if loop.index0 > ns.last_query_index or (enable_thinking is defined and enable_thinking is false) %}
```

The modification preserves historical thinking blocks when thinking is disabled, improving token-prefix consistency across conversational turns.

## Validation Methodology

The research was conducted incrementally across four experimental stages:

1. Offline token-prefix consistency analysis.
2. Controlled conversational API testing.
3. Controlled multi-turn tool-calling API testing.
4. Real-world OpenClaw agent integration testing.

Original and modified templates were evaluated with otherwise unchanged inference server parameters.

## Repository Organization

```text
docs/       Detailed research documentation
templates/  Chat template modification and supporting material
tests/      Reproducible experimental scripts
results/    Sanitized experimental measurements
```

## Reproducing the Offline Experiment

Create an isolated Python environment and install the verified
tokenizer dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Verify template integrity:

```bash
(cd templates && shasum -a 256 -c SHA256SUMS)
```

Run the token-prefix comparison:

```bash
python tests/test_prefix_consistency.py
```

Expected results:

| Template | Token-prefix consistency |
|---|---:|
| Original | 88.57% |
| Experimental | 100.00% |

The test uses a pinned Hugging Face tokenizer revision.
Model weights, PyTorch, and an active inference server are
not required.

## Research Documentation

- [Detailed research and experimental measurements](docs/RESEARCH.md)
- [Research and reproduction environment](docs/ENVIRONMENT.md)
- [Reproduced token-prefix results](results/token_prefix_consistency.txt)
- [Upstream attribution and artifact verification](ATTRIBUTION.md)

Raw inference logs are not distributed with this repository.

## Scope and Limitations

- Results are specific to the tested model and software environment.
- The modification was evaluated with thinking disabled.
- Tool-calling compatibility was validated for a limited set of workflows.
- Broader model behavior and long-context performance require additional testing.
- Cache retention and eviction may affect reproducibility.
- The modification may also preserve nonempty historical reasoning blocks.
- Experiments were limited to small workloads without statistical replication.
- Attribution of the final OpenClaw inference request remains inferred from request timing.
- The modification is experimental and is not an official upstream model update.

## Attribution

This research represents an independent investigation and experimental validation of chat template behavior within the Qwen and MLX inference ecosystem.

Upstream sources, template provenance, and modification history are documented in [ATTRIBUTION.md](ATTRIBUTION.md).

This repository is distributed under the [Apache License 2.0](LICENSE).

## Research Status

- [x] Token-prefix divergence analysis
- [x] Controlled conversational A/B testing
- [x] Controlled tool-calling A/B testing
- [x] OpenClaw integration testing
- [x] Offline token-prefix reproduction script
- [ ] Automated API and OpenClaw reproduction scripts
- [x] Upstream revision verification
- [ ] Broader compatibility testing

## Research Record

Created on: 2026-12-11

Updated on: 2026-12-12

Status: Experimental — independent research