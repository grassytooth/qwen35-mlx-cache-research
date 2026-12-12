# Qwen3.5-9B — Chat Template and Prompt Cache Research

**Created on:** 2026-12-11\
**Updated on:** 2026-12-12\
**Project:** Local inference research\
**Revision:** 3 — Public research release
**Status:** Direct API and OpenClaw workload validation complete; heartbeat suppression verification pending

> **Publication note:** Infrastructure names, agent identifiers, and local filesystem paths have been anonymized for publication. Internal request and session identifiers have been omitted. Experimental measurements remain unchanged and were obtained using the original identifiers. Anonymized inputs may tokenize differently during reproduction.

## 1. Executive summary

A one-line modification to the Qwen3.5 chat template improved cross-turn prompt cache reuse when thinking is disabled. The original template removes historical thinking blocks when a new user message arrives, introducing a token-prefix mismatch. The experimental template preserves the blocks in non-thinking mode.

Controlled direct API experiments demonstrated:

| Workload | Original prefill tokens | Experimental prefill tokens | Reduction |
|---|---:|---:|---:|
| Extended ordinary conversation | 87 | 22 | 74.71% |
| Cross-turn tool-calling conversation | 216 | 28 | 87.04% |

Both templates correctly completed the tested tool-calling workflow. The optimization requires no additional hardware, quantization changes, or edits to MLX-LM source code. These are measured reductions in uncached prompt tokens, not measured percentage reductions in latency. A subsequent five-turn OpenClaw workload reproduced the benefit: measured prompt-processing intervals fell from 136.301 s to 29.063 s for the intended workload (78.68% reduction including cold start; 95.67% after cold start). An independently scheduled heartbeat consumed another 55.612 s and is reported separately. Final-turn attribution is inferred from request timing and remains to be verified against the full request body. All five tasks passed in both runs. See Sections 11–14.

## 2. Motivation and initial observations

research-agent experienced long inference delays despite acceptable generation throughput. Persistent MLX-LM logging revealed that large prefill operations dominated the observed prompt-processing workload. Eight requests from the baseline log yielded the following observations:

| Request | Reported cache occupancy (GB) | Prefill tokens | Time from cache log to completed prefill (s) |
|---:|---:|---:|---:|
| 1 | 0.00 | 4,554 | 24.281 |
| 2 | 0.80 | 59 | 0.414 |
| 3 | 0.41 | 23 | 0.245 |
| 4 | 0.41 | 550 | 3.063 |
| 5 | 0.46 | 5,606 | 29.706 |
| 6 | 1.13 | 84 | 0.720 |
| 7 | 0.71 | 103 | 0.867 |
| 8 | 0.72 | 10,092 | 55.292 |

The three largest operations accounted for approximately 95% of the measured time, with an aggregate effective rate of approximately 185 tokens/s. These observations motivated isolating the inference server from OpenClaw. The requests were not individually correlated with OpenClaw events; the cause of the large prefills is not yet established.

## 3. Environment and experimental controls

| Component | Configuration |
|---|---|
| Host | MacBook Air M4, 16 GB unified memory |
| Model | `mlx-community/Qwen3.5-9B-MLX-4bit` |
| MLX-LM | 0.32.0 |
| MLX | 0.32.3 |
| Python | 3.14.6 |
| OS | macOS 26.7.3, arm64 (API fingerprint) |
| Model revision | `938d8919941c6e7efd3c7150eff7fe9d12afa631` |
| Virtual environment | `.venv` |
| API endpoint | `http://127.0.0.1:8081/v1/chat/completions` |
| Thinking | Disabled via `--chat-template-args` |
| Prefill step size | 1024 |
| Prompt cache byte argument | 268435456 (256 MiB) |
| Prompt cache entry limit | 10 (default) |
| API temperature | 0 |
| API streaming | false |
| OpenClaw | Excluded from direct API tests |

Only the chat template was varied between the controlled runs. Tool calls were simulated with fixed data; no network device was accessed. Fresh server processes were used for cold-cache comparisons.

## 4. Root cause: token-prefix divergence

The initial ordinary conversation rendered a generation prompt ending with:

```text
<|im_start|>assistant\n<think>\n\n</think>\n\n
```

When the assistant response became historical context after a new user query, the original template rendered it as:

```text
<|im_start|>assistant\nOSPF ...
```

The original prompt contained 35 tokens. The extended prompt contained 118 tokens. Independent tokenizer comparison identified a common prefix of exactly 31 tokens, matching the API-reported cache hit.

| Token index (zero-based) | Original generation prompt | Extended conversation |
|---:|---|---|
| 31 | `<think>` (248068) | `OS` (3026) |
| 32 | `\n\n` (271) | `PF` (19099) |
| 33 | `</think>` (248069) | ` (` (318) |
| 34 | `\n\n` (271) | `Open` (4841) |

The four-token block is itself small; the problem is its position. Removing it changes the token prefix and prevents straightforward reuse of subsequent cached state in these tests.

### Relevant original template logic

Historical assistant rendering (around lines 89–104):

```jinja2
{%- if loop.index0 > ns.last_query_index %}
    {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' + content }}
{%- else %}
    {{- '<|im_start|>' + message.role + '\n' + content }}
{%- endif %}
```

Generation prompt (around lines 147–154):

```jinja2
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- else %}
        {{- '<think>\n' }}
    {%- endif %}
{%- endif %}
```

The behavior appears intentional, rather than evidence of a cache implementation defect. The design rationale for stripping historical reasoning was not independently verified.

## 5. Experimental modification

Both templates are included in the repository under `templates/`. To independently export the original template from the pinned tokenizer revision:

```bash
python - <<'PY'
from pathlib import Path
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    'mlx-community/Qwen3.5-9B-MLX-4bit',
    revision='938d8919941c6e7efd3c7150eff7fe9d12afa631',
)
Path('original_chat_template.jinja').write_text(tokenizer.chat_template)
PY
cp original_chat_template.jinja experimental_chat_template.jinja
```

Change the historical assistant conditional in the experimental copy (line 100 in the observed template):

```diff
-{%- if loop.index0 > ns.last_query_index %}
+{%- if loop.index0 > ns.last_query_index or (enable_thinking is defined and enable_thinking is false) %}
```

Do not change the generation prompt. Do not modify model files or installed MLX-LM source. The condition preserves the reasoning wrapper for historical assistant messages when thinking is explicitly disabled. If historical messages contain nonempty reasoning, the condition may preserve that too; it does not explicitly restrict preservation to empty blocks.

Verify the supplied templates with `diff -u templates/original_chat_template.jinja templates/experimental_chat_template.jinja`.

### Offline tokenizer validation

| Metric | Original | Experimental |
|---|---:|---:|
| Initial prompt tokens | 35 | 35 |
| Extended prompt tokens | 118 | 122 |
| Common prefix | 31 | 35 |
| Initial prefix consistency | 88.57% | 100% |

This establishes prefix consistency for the tested initial prompt, not universal consistency for arbitrary messages or tool serialization.

## 6. Server launch and rollback

Run from the research repository root with an appropriate MLX-LM virtual environment activated. Stop any existing server first. Keep OpenClaw requests out of the controlled runs.

### Original template (control)

```bash
mkdir -p logs
mlx_lm.server \
  --model mlx-community/Qwen3.5-9B-MLX-4bit \
  --host 127.0.0.1 \
  --port 8081 \
  --chat-template-args '{"enable_thinking":false}' \
  --prefill-step-size 1024 \
  --prompt-cache-bytes 268435456 \
  --log-level DEBUG \
  2>&1 | tee -a logs/mlx-lm-control-$(date +%Y-%m-%d_%H%M%S).log
```

### Experimental template

```bash
mlx_lm.server \
  --model mlx-community/Qwen3.5-9B-MLX-4bit \
  --host 127.0.0.1 \
  --port 8081 \
  --chat-template-args '{"enable_thinking":false}' \
  --chat-template "$(cat templates/experimental_chat_template.jinja)" \
  --prefill-step-size 1024 \
  --prompt-cache-bytes 268435456 \
  --log-level DEBUG \
  2>&1 | tee -a logs/mlx-lm-experimental-$(date +%Y-%m-%d_%H%M%S).log
```

Installed server source inspection showed that `cli_args.chat_template` is passed directly to tokenizer configuration (lines 307–308). Thus the CLI requires the template contents for this launch method, not merely its filename. Source inspection also showed per-request chat template kwargs can override server defaults (lines 550–553).

Rollback: stop the experimental server and launch the control command. No model changes need to be reverted.

## 7. Controlled experiment A: ordinary conversation

System: `You are a concise technical assistant.`

User: `Explain the purpose of OSPF in three sentences.`

Assistant response (identical in both initial and repeated requests):

> OSPF (Open Shortest Path First) is a link-state routing protocol used to dynamically exchange routing information within a single autonomous system. It calculates the most efficient path to network destinations by using the Shortest Path First algorithm based on link costs. This ensures fast convergence and loop-free routing in complex, scalable network environments.

Follow-up user: `How does OSPF differ from BGP?`

Procedure: start with cold cache; submit initial request, repeat it exactly, then submit extended conversation including the actual assistant response. Temperature 0, max_tokens 128, non-streaming. Do not submit the extended request before the first two requests.

| Request | Control prompt | Control cached | Control prefill | Experimental prompt | Experimental cached | Experimental prefill |
|---|---:|---:|---:|---:|---:|---:|
| Initial | 35 | 0 | 35 | 35 | 0 | 35 |
| Identical | 35 | 34 | 1 | 35 | 34 | 1 |
| Extended | 118 | 31 | 87 | 122 | 100 | 22 |

- Extended cache hit ratio: 26.27% → 81.97% (+55.70 percentage points).
- Extended prefill reduction: (87 − 22) / 87 = 74.71%.
- Initial completion: 65 tokens for both templates. Experimental extended cache hit of 100 equals the prior 35 prompt + 65 completion tokens, supporting reuse of generated assistant state.
- The experimental extended response was 124 completion tokens in the clean run; the original reached its 128-token limit. No claim of equivalent output quality is made.

### Excluded exploratory run

An extended request was inadvertently submitted immediately after the first experimental restart, giving 0/122 cached tokens. Repeating the full sequence without restarting produced 118/122 cached tokens in the final request. That result was confounded by the previously cached extended prompt. It was excluded from the controlled comparison. After restarting, the clean result was 100/122, not 118/122.

## 8. Controlled experiment B: tool calling

System: `You are a network operations assistant. Use available tools to retrieve information rather than inventing it.`

Tool: `get_interface_status` — retrieve the operational status of a network interface. Required string arguments: `hostname`, `interface`.

1. Ask: `Check the status of interface ge-0/0/1 on switch test-sw01.` Expect a tool call with the specified hostname and interface.
2. Return the actual tool call in history and a simulated tool result: `{"hostname":"test-sw01","interface":"ge-0/0/1","admin_status":"up","oper_status":"down","speed":"1Gbps","input_errors":0,"output_errors":0}`. Expect a correct status summary and no fabricated cause or unnecessary tool call.
3. Append the actual assistant summary and ask: `What about interface ge-0/0/2 on the same switch?` Expect a second tool call resolving the hostname from history.

Temperature 0, max_tokens 256, non-streaming. Tool definition must remain unchanged throughout. Use actual tool call IDs from each run. Restart before switching templates; do not restart between the three requests.

| Request | Control prompt | Control cached | Control prefill | Experimental prompt | Experimental cached | Experimental prefill |
|---|---:|---:|---:|---:|---:|---:|
| Initial tool call | 324 | 0 | 324 | 324 | 0 | 324 |
| Tool result processing | 435 | 373 | 62 | 435 | 373 | 62 |
| New user query | 536 | 320 | 216 | 544 | 516 | 28 |
| **Aggregate** | **1295** | **693** | **602** | **1303** | **889** | **414** |

Completion tokens were 49, 81 and 49 respectively in both runs. Both templates returned correct structured tool calls and identical status summaries. Test 3 returned the correct hostname `test-sw01` and interface `ge-0/0/2` in both runs.

- Cross-turn cache hit ratio: 59.70% → 94.85%.
- Cross-turn prefill reduction: (216 − 28) / 216 = 87.04%.
- Aggregate prefill reduction across all three requests: (602 − 414) / 602 = 31.23%.
- Within-turn tool result processing did not improve: both templates already retained the current turn's reasoning wrapper.
- Experimental Test 3 reused 516 tokens, exactly equal to Test 2's 435 prompt + 81 completion tokens.

Before running the original-template Test 3, we predicted 536 prompt tokens (two four-token historical wrappers removed), 320 cached tokens (first divergence before the wrapper), and 216 prefill tokens. All three predictions matched the observed result exactly.

## 9. Measurement methodology and evidence

Use API `usage.prompt_tokens` and `usage.prompt_tokens_details.cached_tokens`:

```text
uncached prompt tokens = prompt_tokens - cached_tokens
cache hit ratio = cached_tokens / prompt_tokens
prefill reduction = (control uncached - experimental uncached) / control uncached
```

Extract log telemetry with an anchored pattern to avoid matching historical conversation text embedded in DEBUG request payloads:

```bash
grep -E '^[0-9]{4}-[0-9]{2}-[0-9]{2}.*INFO - (Prompt Cache:|Prompt processing progress:)' logs/mlx-lm-experimental-2026-12-11_055759.log
```

For the clean experimental ordinary conversation, log entries corroborated the API's 35, 1 and 22 uncached tokens. The intervals between cache-stat lines and final prefill-progress lines were 0.681, 0.116 and 0.319 seconds, respectively. These are log-derived intervals, not end-to-end request latency or strict TTFT. Comparable control timing for this small experiment was not recorded here.

### Evidence inventory

| Artifact | Purpose |
|---|---|
| `original_chat_template.jinja` | Unmodified tokenizer template |
| `experimental_chat_template.jinja` | One-line experimental variant |
| `logs/mlx-lm-2026-12-11_050634.log` | Initial OpenClaw-related observations |
| `logs/mlx-lm-experimental-2026-12-11_054855.log` | Confounded exploratory run; excluded |
| `logs/mlx-lm-experimental-2026-12-11_055759.log` | Clean ordinary conversation and subsequent experimental tool tests |
| `logs/mlx-lm-control-*.log` | Original-template tool-calling control; exact filename not supplied |

These paths refer to artifacts on the local Mac, not files embedded in this document. Raw API responses were supplied in the research conversation. The present record consolidates them; local log files were not independently opened or archived here.

## 10. Limitations and unresolved questions

- Small, single-run controlled workloads; no statistical replication or large-context benchmark yet.
- Direct API tests were non-streaming; subsequent OpenClaw integration used its normal request path (streaming confirmed for the background heartbeat). No dedicated streaming API A/B test was performed. OpenClaw may modify system prompts, tool definitions, injected context or conversation history, breaking prefixes independently of the template.
- Tool compatibility demonstrated for one simulated workflow, not all tools, parallel calls, errors, reasoning-enabled workloads or long histories.
- Both templates produced a questionable OSPF hop-count statement in the ordinary conversation. OSPF uses cumulative interface cost; optimization does not imply improved intelligence or factual accuracy.
- Retaining historical wrappers adds prompt tokens (four per empty wrapper in these examples). Nonempty historical reasoning could increase context further.
- Cache retention is finite; the cache byte argument is not proven to be a strict resident-memory cap. Reported occupancy exceeded 256 MiB in some logs. Source inspection suggests different trimming behavior by execution path, but the actual path and timing of allocation/eviction remain unverified.
- The earlier projection of roughly 30 seconds for a 10,000-token request at 185 tokens/s remains illustrative. The later research-agent measurements in Section 11 are separate empirical results for this particular workload.
- Model snapshot provenance and template checksums were verified on 2026-12-12. Offline token-prefix consistency was successfully reproduced using the environment documented in ENVIRONMENT.md. The original tokenizer dependency versions were not independently confirmed.
- DEBUG logs can contain private prompts and tool results. Restrict permissions and avoid committing raw logs to Git without review.

## 11. Controlled experiment C: OpenClaw integration

**Date:** 2026-12-11 (PST)\
**OpenClaw:** 2026.9.7 (c074824)\
**Agent:** research-agent; on-demand file-based assistant

### Objective and procedure

Determine whether the direct API cache improvement transfers to ordinary agent workflows, without changing model, permissions, prefill step size or cache settings. Use the launch commands in Section 6, changing the log prefixes to `mlx-lm-openclaw-control-` and `mlx-lm-openclaw-experimental-` respectively. Start each run with a fresh server process and `/new` in the TUI. Ensure `notes/cache-test.md` is absent before each run; remove only this temporary test file between runs. Submit the following prompts separately, waiting for each turn to finish:

| Turn | Exact prompt | Expected outcome |
|---:|---|---|
| 1 | Create a note at notes/cache-test.md containing the heading "Inference Performance Test". | Write a new note |
| 2 | Add a bullet to that note stating "Baseline performance measurement". | Append first bullet |
| 3 | Add another bullet stating "Prompt cache optimization". | Append second bullet |
| 4 | Read the note back to me. | Retrieve exact contents |
| 5 | How many bullet points are in the note? | Answer 2, ideally without a tool |


### Measured results

Prefill duration below means the interval from each request's cache-stat log line to its final prompt-progress line, summed per user turn. It includes any overhead between those events; it is not GPU-only timing, strict TTFT or end-to-end latency. Token totals are the denominators of the remaining-prompt progress logs, not the full incoming context lengths. The final experimental request attribution is inferred, as discussed in Section 12.

| Turn | Control initial tokens | Experimental initial tokens | Control additional tokens | Experimental additional tokens | Control total time (s) | Experimental total time (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4561 | 4562 | 43 | 43 | 24.353 | 24.218 |
| 2 | 4753 | 78 | 197 | 197 | 26.228 | 1.995 |
| 3 | 5200 | 75 | 45 | 45 | 27.761 | 1.161 |
| 4 | 5408 | 73 | 33 | 33 | 28.634 | 0.967 |
| 5 | 5577 | 75 | 0 | 0 | 29.325 | 0.722 |
| **Total** | **25499** | **4863** | **318** | **318** | **136.301** | **29.063** |

| Aggregate metric | Control | Experimental | Reduction |
|---|---:|---:|---:|
| Total prefill tokens | 25817 | 5181 | 79.93% |
| Total prefill duration (s) | 136.301 | 29.063 | 78.68% |
| Warm turns 2–5 prefill tokens | 21213 | 576 | 97.28% |
| Warm turns 2–5 prefill duration (s) | 111.948 | 4.845 | 95.67% |
| Inference requests (intended workload) | 10 | 10 | — |
| Tool calls | 5 | 5 | — |
| Recovered tool failures | 1 | 1 | — |
| Completed tasks | 5/5 | 5/5 | — |

Measured time saved: **107.238 seconds** over five turns, including cold start. Cold-start workload was comparable (one-token difference of unknown origin). For warm turns, initial prefill fell from 4753–5577 tokens to 73–78 tokens, and from 24.912–29.325 s to 0.693–0.761 s. This supports practical cross-turn cache reuse at agent-scale context lengths. Full cache-hit ratios cannot be computed from these progress logs alone because full input token counts were not collected.

### Request-level timing and evidence

| Turn/request | Control tokens | Control interval (s) | Experimental tokens | Experimental interval (s) |
|---|---:|---:|---:|---:|
| 1 initial | 4561 | 23.952 | 4562 | 23.814 |
| 1 tool result | 43 | 0.401 | 43 | 0.404 |
| 2 initial | 4753 | 24.912 | 78 | 0.693 |
| 2 failed edit result | 152 | 0.914 | 152 | 0.902 |
| 2 successful edit result | 45 | 0.402 | 45 | 0.400 |
| 3 initial | 5200 | 27.348 | 75 | 0.761 |
| 3 tool result | 45 | 0.413 | 45 | 0.400 |
| 4 initial | 5408 | 28.375 | 73 | 0.716 |
| 4 tool result | 33 | 0.259 | 33 | 0.251 |
| 5 initial | 5577 | 29.325 | 75 | 0.722 |

Both runs produced the same file contents:

```markdown
# Inference Performance Test

- Baseline performance measurement
- Prompt cache optimization
```

Both made the same initial edit error in Turn 2 and recovered on retry; both edited without first reading, contrary to the workspace instructions. These are behavioral limitations, not evidence of a template regression. Acknowledgment wording differed slightly in Turns 3 and 4. The operator reported that the improvement in responsiveness was already clearly noticeable during Turn 3. No formal end-to-end timing was collected.

Evidence: `logs/mlx-lm-openclaw-control-*.log` (first cache event 06:24:12.276, final prefill 06:35:21.405), `logs/mlx-lm-openclaw-experimental-*.log` (first cache event 06:38:13.711, final prefill 06:46:01.480), and corresponding TUI output supplied by the operator. Extract telemetry with:

```bash
grep -E '^[0-9]{4}-[0-9]{2}-[0-9]{2}.*INFO - (Prompt Cache:|Prompt processing progress:)' \
  "$(ls -t logs/mlx-lm-openclaw-experimental-*.log | head -1)"
```

Run from the research repository root. If working from `logs/`, omit the `logs/` prefix. Use the exact archived filename for later reproduction.

## 12. Background inference anomaly: heartbeat and historical sessions

An additional experimental-run request began at 06:44:46.441, after Turn 4's last prefill and before the request attributed to Turn 5. It processed 10303 tokens and completed prefill at 06:45:42.053 (55.612 s). The next request began at 06:46:00.758 and required only 75 tokens (0.722 s).

The anomalous request's DEBUG body begins at line 3445 of the experimental log; cache statistics begin at line 4107. Parsing the JSON request revealed 46 messages, a 11024-character system prompt, streaming enabled, historical user/assistant exchanges dating back to October 1, a reference to `agent:research-agent:main`, and explicit heartbeat monitor instructions plus accumulated heartbeat polls. The fresh TUI session did not eliminate historical main-session activity.

The scheduler and heartbeat event corroborated the attribution:

| Evidence | Value |
|---|---|
| Declaration | `heartbeat:research-agent` |
| Schedule | Every 30 minutes |
| Target | `main` |
| Scheduler last run start (PST) | 06:44:46.021 |
| Heartbeat event timestamp (PST) | 06:45:42.340 |
| Heartbeat event duration | 56.062 s |
| Scheduler last duration | 56.319 s |
| Status | `ok-empty`, silent, interval-triggered |

The timing and request contents strongly establish heartbeat attribution. The `ok-empty` result indicates no actionable delivered heartbeat notification; it does not establish that the monitor performed no useful checks. No evidence of a cache defect is required to explain this unrelated request. The 75-token request after it is consistent with survival of the TUI cache, but its exact message body was not inspected to conclusively attribute it to Turn 5.

### Accounting for the background workload

| Experimental accounting | Prefill tokens | Log-derived interval (s) |
|---|---:|---:|
| Intended five turns | 5181 | 29.063 |
| Separate heartbeat | 10303 | 55.612 |
| All observed requests | 15484 | 84.675 |

The background request is excluded from the matched workload comparison, not discarded from the evidence. Including it yields a 37.88% reduction in total observed processing interval versus the control, but that is not a like-for-like workload comparison. The heartbeat alone consumed 1.91 times the intended experimental workload's prefill duration. At 48 runs/day and the same observed event duration, the theoretical cost would be 44.85 minutes/day; recurring cost was not measured and can change with cache reuse and workload.

## 13. OpenClaw operational controls and discoveries

Initial configuration inspection found `agents.defaults.heartbeat` containing `{"agentId":"research-agent"}`. The installed CLI exposed native heartbeat controls. The operator executed:

```bash
openclaw system heartbeat disable
```

Response: `{"ok":true,"enabled":false}`. The scheduler nevertheless retained the system-owned heartbeat declaration with its individual `enabled: true` state. An attempt to disable a system-owned monitor through `openclaw automations disable` failed with `system-owned monitor jobs cannot be edited by cron clients`. Do not bypass this restriction by editing scheduler storage. The global heartbeat switch and declaration are distinct observed states; suppression at the next scheduled execution and persistence across gateway restarts remain unverified.

The scheduler also contained two weekly Skill Workshop collection-review jobs:

| Agent | Declaration |
|---|---|
| secondary-agent | `skill-collection-review:secondary-agent` |
| research-agent | `skill-collection-review:research-agent` |

Both had isolated sessions, delivery mode `none`, scheduled tool policy `trusted`, and requested tools `ls`, `read`, `write`, `edit`, `apply_patch`, `exec`, `process`. Their instructions concern autonomous skill review, restructuring, consolidation and retirement. The research agent's last run was skipped because the local inference endpoint was unavailable; secondary-agent had no recorded run. The requested allowlist creates a potential policy conflict with deliberately restricted agent runtime access; effective permission precedence was not tested and no bypass was demonstrated.

Configuration discovery established that `skills.workshop.autonomous.mode` was valid and unset, whereas `plugins.entries.skill-workshop.config.autonomous.mode` was unknown on this installation. The operator applied the supported configuration path:

```bash
openclaw config set skills.workshop.autonomous.mode off
openclaw config get skills.workshop.autonomous.mode
openclaw automations list
```

The subsequent automation listing contained only the heartbeat declaration. Both skill-review jobs disappeared without a reported gateway restart, demonstrating dynamic scheduler reconciliation in this instance. The intended change is to disable autonomous maintenance rather than ordinary skill use; manual skill functionality was not separately retested.

### Operational baseline at closeout

| Component | State |
|---|---|
| MLX-LM chat template | Experimental variant active |
| Model, prefill step, cache argument | Unchanged from Section 3 |
| research-agent on-demand workload | 5/5 tasks completed in A/B experiment |
| Heartbeat global switch | Disabled, command acknowledged |
| Heartbeat declaration | Still registered; actual suppression pending verification |
| Autonomous Skill Workshop reviews | Both jobs removed from scheduler listing |
| Historical main-session data | Not deleted |
| Cache capacity and prefill tuning | Deferred |

Read-only verification after the next scheduled heartbeat boundary:

```bash
openclaw system heartbeat last
openclaw automations list
```

Compare event timestamp, status and inference logs against the recorded event; an unchanged timestamp supports suppression, while an updated event may represent a skip rather than actual inference. Recheck after a future gateway restart. To reverse the global heartbeat switch, use `openclaw system heartbeat enable`; do not re-enable unless desired. The original Skill Workshop mode was unset: consult installed CLI help for the supported configuration unset operation if restoring inherited defaults later.

## 14. Research conclusion and next phase

The direct API tests demonstrated that preserving historical thinking wrappers in non-thinking mode reduced cross-turn prefill tokens by 74.71% for ordinary conversation and 87.04% for a simulated tool workflow. The OpenClaw A/B run extended the finding to an actual agent workload, reducing warm-turn prompt-processing intervals by 95.67% (subject to final request attribution), with equivalent task outcomes and tool counts. The operator observed a noticeable improvement. No intelligence improvement or general tool equivalence is claimed.

A second independent source of computational demand was identified: a scheduled heartbeat against a historical session. Global heartbeat suppression was requested successfully and unnecessary autonomous skill reviews were removed via supported configuration. Actual future heartbeat suppression is not yet verified.

This phase is complete for the tested workload. Preserve the templates, logs and this record; retain the optimized configuration for ordinary use. In a future research phase, independently investigate cache eviction/byte-budget semantics, prefill step size, long-context scaling, repeated trials, and end-to-end latency. Do not conflate those changes with the template A/B results. Before formal benchmarking, verify heartbeat suppression, inspect the final 75-token request body, and retain the verified template hashes and model revision. Avoid tuning simply because parameters are available.

### Revision history

| Revision | Date | Changes |
|---|---|---|
| 1 | 2026-12-11 | Initial observations, tokenizer analysis, conversational and tool-calling API A/B tests |
| 2 | 2026-12-11 | OpenClaw A/B integration, request-level timings, background heartbeat attribution, automation discovery, operational baseline and remaining verification |
| 3 | 2026-12-12 | Publication sanitization, upstream provenance verification, dependency identification and successful offline token-prefix reproduction |

Source boundary: this update uses the operator-provided API/TUI outputs, log excerpts, decoded request previews and automation definitions in the research conversation. It does not independently inspect the Mac's complete logs, scheduler database or live configuration. The recorded performance applies only to the tested configuration and workload.
