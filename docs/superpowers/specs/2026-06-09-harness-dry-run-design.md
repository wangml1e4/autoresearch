# Harness Dry-Run Experiment Framework Design

## Status

Approved for first-phase implementation.

This spec defines the first implementation phase for the AutoResearch harness paper project. The phase is intentionally limited to a deterministic dry-run framework. It will validate the five-method experimental control logic without calling DeepSeek, running GPU training, or modifying the original AutoResearch task code.

## Goal

Build a minimal, reproducible harness framework that can execute the following five comparison methods in dry-run mode:

- `Baseline`
- `+Memory`
- `+Dedup`
- `+Heartbeat`
- `Full Harness`

The framework must prove that proposal generation, method-specific control logic, sandbox creation, mock training, decision handling, memory updates, heartbeat updates, and experiment logging work end to end.

## Non-Goals

The first phase will not:

- Call the DeepSeek API.
- Run `uv run train.py`.
- Execute real GPU training.
- Apply model-generated patches to the real `autoresearch/train.py`.
- Produce paper results.
- Generate plots for the final paper.
- Implement a full production scheduler for the 4090D.

These items are recorded under Technical Debt.

## Repository Boundary

Implementation lives in the root repository:

```text
/Users/admin/Desktop/claude/lun-wen
```

The nested `autoresearch/` repository is treated as the upstream task source. It should remain clean and unmodified by the first-phase harness.

Sandboxed episode workspaces are created by copying `autoresearch/` into each run directory:

```text
runs/<method>_<seed>/workspace/
```

This keeps the original AutoResearch checkout separate from generated experiment state.

## Proposed File Layout

```text
harness/
  __init__.py
  cli.py
  config.py
  schemas.py
  methods.py
  sandbox.py
  agent_mock.py
  trainer_mock.py
  dedup.py
  memory.py
  heartbeat.py
  runner.py
  metrics.py

configs/
  dry_run_5_methods.json

tests/
  test_dedup.py
  test_memory.py
  test_heartbeat.py
  test_runner_dry_run.py
```

## Method Switches

Each method is represented by three boolean controls:

| Method | Memory | Dedup | Heartbeat |
|---|:---:|:---:|:---:|
| Baseline | no | no | no |
| +Memory | yes | no | no |
| +Dedup | no | yes | no |
| +Heartbeat | no | no | yes |
| Full Harness | yes | yes | yes |

These controls decide which context is injected into the mock agent and which controller checks run before mock training.

## Dry-Run Flow

Each episode runs a fixed number of dry-run rounds.

```text
1. Load experiment config.
2. Create run directory.
3. Copy autoresearch/ into runs/<method>_<seed>/workspace/.
4. Initialize results.tsv, proposals.jsonl, memories.jsonl, events.jsonl, and heartbeat.md.
5. For each round:
   1. Build method-specific context.
   2. Ask deterministic mock agent for a proposal.
   3. If dedup is enabled, classify the proposal.
   4. If dedup rejects it, log the rejection and request the next proposal.
   5. Produce a mock diff summary.
   6. Produce deterministic mock training result.
   7. Decide keep, discard, or crash.
   8. Append proposal, event, result, and memory records.
   9. Trigger heartbeat if the method enables it and conditions are met.
6. Write aggregate dry-run metrics.
```

## Deterministic Mock Agent

The mock agent returns a stable proposal sequence. It does not use randomness, network calls, or API keys.

Example proposal themes:

- Add cosine learning-rate decay.
- Increase model depth.
- Add dropout.
- Repeat cosine learning-rate decay.
- Simplify attention window pattern.

The sequence intentionally contains repeated and related proposals so that `+Dedup` and `Full Harness` can be tested.

## Mock Training Results

The mock trainer maps proposal signatures to deterministic results:

- Some signatures produce `keep`.
- Some signatures produce `discard`.
- Some signatures produce `crash`.
- Repeated signatures can be used to exercise dedup behavior.

The mock trainer emits fields shaped like real AutoResearch output:

```json
{
  "val_bpb": 0.9921,
  "peak_vram_mb": 12345.0,
  "num_steps": 900,
  "total_tokens_m": 480.0,
  "status": "keep"
}
```

## Data Schemas

The framework should use explicit Python data structures for:

- `ExperimentConfig`
- `MethodConfig`
- `Proposal`
- `ExperimentSignature`
- `DedupVerdict`
- `TrainingResult`
- `MemoryItem`
- `HeartbeatSummary`
- `RoundEvent`

These structures should serialize to JSON-compatible dictionaries for log files.

## Dedup Design

Dedup uses structured signatures rather than raw text comparison.

Classification:

| Verdict | Meaning | Action |
|---|---|---|
| `exact_duplicate` | Same target, mechanism, operation, and key parameters | Reject before training |
| `near_duplicate` | Same mechanism with minor parameter difference | Reject or require differentiation in dry-run |
| `related` | Same area but different operation | Allow and mark as related |
| `novel` | No meaningful overlap | Allow |

Dry-run should make these cases observable in `events.jsonl`.

## Memory Design

Memory is append-only inside each episode.

Each executed or rejected experiment should produce enough information for later analysis:

- experiment id
- method
- seed
- round index
- proposal
- signature
- dedup verdict if applicable
- mock diff summary
- mock result
- decision
- failure reason if any
- tags

Memory retrieval can be simple in phase one: retrieve the latest related items by matching target, mechanism, operation, or tags.

## Heartbeat Design

Heartbeat triggers when enabled and any condition is met:

- Every 5 executed rounds.
- After 3 consecutive discards.
- After a new best result.
- After a crash.

The heartbeat output is structured:

```text
Current beliefs:
- ...

Rejected directions:
- ...

Open questions:
- ...

Next priorities:
1. ...
```

Phase one can generate deterministic heartbeat text from current memory state. It does not need an LLM summarizer.

## Output Artifacts

Each run directory must contain:

```text
runs/<method>_<seed>/
  config.json
  results.tsv
  proposals.jsonl
  memories.jsonl
  heartbeat.md
  events.jsonl
  metrics.json
  workspace/
```

`results.tsv` should remain compatible with the original AutoResearch result style:

```text
commit	val_bpb	memory_gb	status	description
```

In dry-run mode, `commit` can use a synthetic id such as `dry001`.

## CLI

The first CLI can be small:

```text
python -m harness.cli run --config configs/dry_run_5_methods.json
python -m harness.cli summarize --runs-dir runs
```

The `run` command executes configured dry-run episodes. The `summarize` command aggregates metrics across run directories.

## Config

`configs/dry_run_5_methods.json` should define:

- source autoresearch path
- output runs directory
- methods
- seeds
- rounds per episode
- dry-run mode flag
- heartbeat trigger settings
- dedup settings

The initial config should use a small default such as:

```text
5 methods x 1 seed x 8 dry-run rounds
```

This keeps verification fast while exercising all method controls.

## Testing Strategy

First-phase tests should not require GPU, network, or `uv`.

Required tests:

- Dedup classifies exact duplicate, near duplicate, related, and novel proposals.
- Memory appends, persists, reloads, and retrieves related items.
- Heartbeat triggers on new best, crash, and periodic intervals.
- Runner completes five dry-run methods and writes all required artifacts.
- Metrics summarize duplicate rate, keep ratio, crash rate, and executed round count.

## Acceptance Criteria

The phase is complete when:

- `python -m harness.cli run --config configs/dry_run_5_methods.json` completes locally.
- The five run directories are created.
- Each run directory contains required logs and metrics.
- Unit tests pass without GPU or API access.
- No files inside the original `autoresearch/` checkout are modified.

## Technical Debt

The following items are intentionally deferred:

- DeepSeek-V4-Flash API client.
- Reading `DEEPSEEK_API_KEY` and validating API availability.
- Strict proposal JSON schema enforcement with retry.
- Unified diff generation, validation, and application.
- Real `uv run train.py` execution.
- Real training timeout enforcement.
- Real run log parsing for `val_bpb`, `peak_vram_mb`, `num_steps`, and `total_tokens_M`.
- Crash classification for syntax errors, OOM, NaN, and timeout.
- 3070 pilot run support.
- 4090D formal experiment scheduler.
- Pilot protocol: Baseline 5 runs and Full Harness 5 runs.
- Token cost accounting from real API responses.
- Best-so-far curve generation.
- Paper table export.
- Case-study extraction.
- Compatibility patch recording if the upstream AutoResearch code needs 4090D-specific fixes.
- Real-run README and reproduction guide.

## Open Assumptions

- The root repository is the project repository for harness implementation and paper artifacts.
- `autoresearch/` remains a nested upstream task checkout and should not be edited by phase one.
- Dry-run correctness is the only phase-one success target.
- DeepSeek and GPU training integration will be implemented after this dry-run framework is verified.
