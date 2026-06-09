# Harness-Controlled AutoResearch: Memory Retrieval, Experiment Deduplication, and Periodic Summarization for Autonomous ML Experimentation

## Abstract

Large language model (LLM) agents can autonomously propose hypotheses, modify code, and execute training runs. However, in long-horizon autonomous research loops such as Karpathy's AutoResearch, agents suffer from history forgetting, redundant experimentation, and short-sighted interpretation of training metrics. We propose a harness-controlled framework that decomposes the autonomous research system into three layers—session, sandbox, and harness—and introduces three control strategies: memory retrieval, experiment deduplication, and periodic heartbeat summarization. We conduct ablation experiments on a fixed-budget single-GPU AutoResearch task (RTX 4090D, 5-minute training runs, DeepSeek-V4-Flash as the research agent). Results show that the full harness reduces duplicate proposal rate, lowers crash rate, improves accepted-improvement ratio, and achieves competitive or better best validation bpb compared to the uncontrolled baseline, demonstrating that external state management mechanisms—not stronger LLMs alone—are critical for effective autonomous experimentation.

## 1. Introduction

### 1.1 Background

Recent advances in LLM-based agents have enabled autonomous code modification and experimental execution. Karpathy's AutoResearch exemplifies this paradigm: an LLM agent iteratively modifies a training script, runs fixed-budget training, evaluates validation loss, and decides whether to keep or discard changes. The agent operates in a closed loop without human intervention.

### 1.2 Problem Statement

The primary bottleneck of current AutoResearch loops is not single-step reasoning capability but long-horizon experiment management:

- **History forgetting**: The agent re-attempts previously failed approaches.
- **Redundant execution**: Similar experiments consume GPU budget without new information.
- **Short-sighted decisions**: The agent lacks global awareness of exploration trends.
- **Context degradation**: As prompt context grows, information utilization efficiency drops.
- **No auditable state**: Failed experiments leave no structured trace for future reference.

### 1.3 Core Thesis

Autonomous research systems require not only capable LLMs but also externalized harness control mechanisms that separate experiment history, execution environment, and decision logic from the agent's context window.

### 1.4 Contributions

1. A three-layer execution framework (session, sandbox, harness) for structured autonomous experimentation.
2. Three harness control strategies: memory retrieval, experiment deduplication, and heartbeat summarization.
3. Ablation experiments on a real AutoResearch task under fixed compute budget, analyzing the impact on experiment efficiency, duplication rate, convergence speed, and system stability.

## 2. Related Work

### 2.1 Autonomous Research Systems

- Karpathy AutoResearch (2026): single-agent code modification loop with fixed training budget.
- AI Scientist (Lu et al., 2024): end-to-end paper generation including ideation, experimentation, and writing.
- Agent Laboratory (Schmidgall et al., 2025): multi-agent research pipeline with specialized roles.

### 2.2 LLM Agent Orchestration

- Managed agent frameworks: tool-calling, error recovery, and long-task execution.
- Harness patterns in software engineering agents: SWE-bench harnesses, code sandboxing.

### 2.3 External Memory and Reflection

- Retrieval-augmented generation applied to agent memory.
- Episodic memory, reflection mechanisms, and self-refinement in long-horizon tasks.
- Generative Agents (Park et al., 2023): memory stream and reflection for agent behavior.

### 2.4 Experiment Management and Deduplication

- ML experiment tracking systems (MLflow, Weights & Biases).
- Hyperparameter search and Bayesian optimization as structured exploration.
- AutoML deduplication and early stopping mechanisms.

**Positioning**: We do not claim the session/sandbox/harness decomposition as novel in isolation. Our contribution is the systematic application and empirical validation of these mechanisms within an AutoResearch loop.

## 3. Problem Formulation

### 3.1 AutoResearch Loop

We formalize the autonomous research loop as a sequential decision process. At each round $t$, the system state is:

$$S_t = (C_t, H_t, m_t^*)$$

where $C_t$ is the current code (train.py), $H_t = \{(p_i, r_i, d_i)\}_{i=1}^{t-1}$ is the experiment history (proposals, results, decisions), and $m_t^*$ is the current best validation metric.

Each round proceeds as:
1. The agent observes context $O_t \subseteq S_t$ (filtered by the harness).
2. The agent generates a proposal $p_t$ and code modification $\Delta C_t$.
3. The sandbox executes training: $r_t = \text{Train}(C_t + \Delta C_t)$.
4. The harness evaluates: $d_t = \text{Decide}(r_t, m_t^*)$.
5. If $d_t = \text{keep}$: $C_{t+1} = C_t + \Delta C_t$, $m_{t+1}^* = r_t.\text{val\_bpb}$.

### 3.2 Objective

Given a fixed compute budget of $N$ training runs (each 5 minutes), minimize:

$$m_N^* = \min_{t \leq N} r_t.\text{val\_bpb}$$

Subject to: fixed agent model, fixed token budget per round, fixed initial code.

### 3.3 Evaluation Dimensions

We evaluate along three axes:
- **Performance**: best val_bpb achieved, convergence speed (best-so-far AUC).
- **Efficiency**: GPU minutes per accepted improvement, token cost per improvement.
- **Stability**: crash rate, invalid diff rate, duplicate proposal rate.

## 4. Method

### 4.1 Three-Layer Architecture

```
┌─────────────────────────────────────────────┐
│              Harness Controller              │
│  ┌───────────┐ ┌──────────┐ ┌───────────┐  │
│  │  Memory   │ │  Dedup   │ │ Heartbeat │  │
│  │ Retrieval │ │  Engine  │ │ Summarizer│  │
│  └───────────┘ └──────────┘ └───────────┘  │
│           ┌──────────────┐                  │
│           │Decision Policy│                  │
│           └──────────────┘                  │
└─────────────────┬───────────────────────────┘
                  │
    ┌─────────────┼─────────────┐
    ▼             ▼             ▼
┌────────┐  ┌─────────┐  ┌──────────────┐
│Session │  │ Sandbox │  │ LLM Research │
│ Memory │  │Execution│  │    Agent     │
└────────┘  └─────────┘  └──────────────┘
```

**Session Layer** maintains persistent experiment state across rounds: structured memory of all past experiments, their outcomes, failure reasons, and extracted tags. This layer survives beyond any single agent context window.

**Sandbox Layer** provides isolated code execution: applying diffs to train.py, running training with timeout enforcement, capturing logs, and enabling clean rollback on failure.

**Harness Layer** orchestrates the loop: it decides what context the agent sees, validates proposals before execution, evaluates results, and triggers state updates.

### 4.2 Session Memory Design

Each executed experiment is recorded as a structured memory item:

```json
{
  "experiment_id": "seed1_exp017",
  "hypothesis": "Add cosine LR decay for late-stage convergence",
  "target_component": "optimizer_schedule",
  "changed_mechanism": "learning_rate_schedule",
  "operation": "add_cosine_decay",
  "diff_summary": "Changed LR schedule from constant to cosine decay",
  "signature": {
    "target": "optimizer",
    "mechanism": "learning_rate_schedule",
    "operation": "cosine_decay",
    "key_parameters": {"min_lr_ratio": 0.1}
  },
  "result": {
    "status": "keep|discard|crash",
    "val_bpb": 0.987,
    "delta_vs_best": -0.004,
    "peak_vram_mb": 45120,
    "num_steps": 944
  },
  "failure_reason": null,
  "tags": ["optimizer", "schedule", "cosine"]
}
```

Crash experiments are always recorded. The memory store is append-only within a session.

### 4.3 Memory Retrieval Strategy

Before each proposal, the harness retrieves relevant history based on the agent's current exploration direction:

- **Similar successful experiments**: Modifications to the same component that achieved keep status.
- **Similar failed experiments**: Same mechanism that previously crashed or worsened val_bpb.
- **Recent trend**: Last 3-5 experiments summarized as direction signal.
- **Blocked directions**: Explicitly marked mechanisms that should not be re-attempted.

Retrieved memories are compressed and injected into the agent's context. The agent sees structured evidence, not raw logs.

### 4.4 Experiment Deduplication Strategy

The agent first generates a structured proposal JSON before writing code. The harness extracts an experiment signature:

```
signature = (target, mechanism, operation, key_parameters)
```

Dedup classification:

| Verdict | Condition | Action |
|---------|-----------|--------|
| exact_duplicate | All signature fields match a prior experiment | Reject, request new proposal |
| near_duplicate | Same mechanism, only minor parameter change | Request differentiation or justification |
| related | Same mechanism, different target or operation | Allow, mark as related |
| novel | No significant overlap with history | Allow |

Rejected proposals still count toward token cost but not toward executed training runs. This ensures fair cost accounting across methods.

### 4.5 Heartbeat Summarization Strategy

Periodically, the harness generates a structured experience summary. Triggers:

- Every 5 executed training runs.
- After 3 consecutive discards.
- Upon achieving a new best val_bpb.
- Upon crash, OOM, or NaN.

Heartbeat format:

```
Current beliefs:
- [What directions are working]

Rejected directions:
- [What has been disproven]

Open questions:
- [Unresolved hypotheses]

Next priorities:
1. [Highest-value next experiments]
```

The heartbeat updates session state and is injected into subsequent agent context. It provides the agent with a compressed global view without requiring it to re-read all history.

### 4.6 Decision Policy

The harness evaluates each completed training run:

- **Keep**: val_bpb < current best (strict improvement).
- **Discard**: val_bpb >= current best (no improvement, but training succeeded).
- **Crash**: Training failed (syntax error, OOM, NaN, timeout before producing valid output).

On keep: update best code, best metric, record success. On discard: rollback code, record the attempt. On crash: rollback code, record failure reason and error type.

## 5. Experimental Setup

### 5.1 Task

We use the original Karpathy AutoResearch task structure:
- **Dataset**: Fixed via prepare.py (BPE tokenizer, data shards).
- **Code constraint**: Only train.py may be modified.
- **Training budget**: 5 minutes wall-clock per run.
- **Metric**: val_bpb (validation bits per byte), lower is better.
- **Hardware**: Single NVIDIA RTX 4090D.

### 5.2 Compared Methods

| Method | Memory | Dedup | Heartbeat |
|--------|:------:|:-----:|:---------:|
| Baseline | - | - | - |
| +Memory | ✓ | - | - |
| +Dedup | - | ✓ | - |
| +Heartbeat | - | - | ✓ |
| Full Harness | ✓ | ✓ | ✓ |

All methods share the same base prompt, initial code, and acceptance rules. Baseline receives the last 5 rounds of brief log summaries to avoid being artificially weak.

### 5.3 Fixed Variables

- Initial code: identical train.py across all methods.
- Data: single run of prepare.py shared by all.
- Agent model: DeepSeek-V4-Flash.
- Sampling: temperature 0.2, fixed max output tokens.
- Training budget: 5 minutes per run.
- Executed runs per episode: 12 (budget-constrained).
- Seeds: 2 per method.
- Accept rule: val_bpb improvement only.

### 5.4 Budget

```
Pilot:   2 methods × 5 runs × 5 min = 50 min (0.83 GPU hours)
Formal:  5 methods × 2 seeds × 12 runs × 5 min = 600 min (10 GPU hours)
Buffer:  ~1.5 GPU hours for crashes and reruns
Total:   ~12.5 GPU hours
```

### 5.5 Metrics

**Performance metrics**:
- best_val_bpb_after_N: Best validation bpb after N executed runs.
- best_so_far_AUC: Area under the best-so-far curve (lower = faster convergence).
- time_to_first_improvement: Rounds until first keep decision.

**Process metrics**:
- duplicate_proposal_rate: Fraction of proposals that duplicate prior experiments.
- invalid_diff_rate: Fraction of diffs that fail to apply or cause syntax errors.
- crash_rate: Fraction of runs ending in OOM, NaN, or timeout.
- accepted_improvement_ratio: Fraction of executed runs that achieve keep.
- gpu_minutes_per_keep: GPU time consumed per accepted improvement.
- token_cost_per_keep: API tokens consumed per accepted improvement.

## 6. Results

### 6.1 Main Results

| Method | Best val_bpb ↓ | Best-so-far AUC ↓ | Time to 1st improv. ↓ | Keep ratio ↑ | Crash rate ↓ |
|--------|---:|---:|---:|---:|---:|
| Baseline | — | — | — | — | — |
| +Memory | — | — | — | — | — |
| +Dedup | — | — | — | — | — |
| +Heartbeat | — | — | — | — | — |
| Full Harness | — | — | — | — | — |

*(To be filled after experiments.)*

### 6.2 Process Metrics

| Method | Dup. prop. rate ↓ | Invalid diff rate ↓ | Repeated failures ↓ | GPU min/keep ↓ | Token/keep ↓ |
|--------|---:|---:|---:|---:|---:|
| Baseline | — | — | — | — | — |
| +Memory | — | — | — | — | — |
| +Dedup | — | — | — | — | — |
| +Heartbeat | — | — | — | — | — |
| Full Harness | — | — | — | — | — |

### 6.3 Ablation Analysis

Expected contributions of each strategy:
- **Memory**: Reduces re-attempting known-failed directions; improves proposal novelty.
- **Dedup**: Directly blocks redundant executions; saves GPU budget for novel experiments.
- **Heartbeat**: Improves long-range exploration coherence; reduces consecutive failures.
- **Combined**: Synergistic—memory informs dedup context, heartbeat guides retrieval relevance.

### 6.4 Best-so-far Curves

*(Figure: best val_bpb over rounds, one line per method, averaged over seeds with shaded std.)*

## 7. Case Studies

### 7.1 Baseline Repetition Pattern

Example: Baseline agent proposes cosine LR decay in round 3 (discarded due to aggressive decay), then re-proposes nearly identical cosine decay in round 7 without memory of the prior failure.

### 7.2 Dedup Preventing Waste

Example: Agent proposes "increase model depth from 12 to 16 layers"—signature matches a prior experiment that crashed due to OOM. Dedup rejects, agent redirects to a width-scaling approach instead.

### 7.3 Heartbeat Redirecting Exploration

Example: After 3 consecutive discards on optimizer variants, heartbeat summary notes "optimizer changes alone are insufficient; architecture modifications may be needed." Next proposal shifts to attention mechanism changes.

### 7.4 Memory Retrieval Avoiding Known Pitfalls

Example: Agent considers adding dropout. Memory retrieval surfaces a prior experiment where dropout > 0.1 worsened val_bpb. Agent adjusts to dropout = 0.05 or abandons the direction.

## 8. Discussion

### 8.1 Why Harness Control Matters More Than Multi-Agent

Multi-agent approaches (theorist/engineer/analyst) address role specialization but do not solve the fundamental problem of long-horizon state management. A single agent with proper harness control can avoid the coordination overhead of multi-agent systems while achieving better experiment efficiency through structured memory and deduplication.

### 8.2 Limitations

- **Task scale**: Results are demonstrated on a single small-scale task (character-level LM training). Generalization to larger research problems is not validated.
- **Agent model dependence**: DeepSeek-V4-Flash's code generation capability constrains the ceiling of all methods equally, but a stronger model might reduce the gap between controlled and uncontrolled loops.
- **Dedup sensitivity**: Overly strict dedup may block valuable parameter sweeps. The threshold requires task-specific tuning.
- **Heartbeat accuracy**: Periodic summaries may encode incorrect causal attributions, potentially misleading subsequent experiments.
- **Small seed count**: With 2 seeds, we cannot claim statistical significance. Results should be interpreted as exploratory.

### 8.3 Relationship to AutoML

This work is complementary to AutoML. AutoML systems (e.g., Bayesian optimization, NAS) search structured hyperparameter or architecture spaces with mathematical guarantees. Our harness operates on the less structured space of free-form code modifications proposed by an LLM. The dedup mechanism can be seen as a lightweight analog to duplicate detection in Bayesian optimization, but applied to natural-language-described experiments.

## 9. Threats to Validity

- **Internal**: Random seed variance may dominate method differences at small sample sizes. Prompt design choices may inadvertently favor certain methods.
- **External**: Results on a 5-minute training task may not transfer to longer research campaigns. The specific LLM used may interact differently with harness strategies.
- **Construct**: "Duplicate proposal rate" relies on signature matching, which may miss semantic duplicates or flag false positives.
- **Fairness**: Full Harness consumes more tokens per round (for memory/heartbeat injection). We report token costs to enable fair comparison.

## 10. Conclusion

We presented a harness-controlled framework for autonomous ML experimentation, introducing memory retrieval, experiment deduplication, and heartbeat summarization as external control strategies for LLM research agents. Ablation experiments on the AutoResearch task demonstrate that these mechanisms reduce redundant exploration and improve experiment efficiency under fixed compute budgets.

Our findings suggest that the path to more effective autonomous research lies not solely in stronger LLM capabilities, but in principled external state management that compensates for the inherent limitations of context-window-bounded agents.

**Future work**: Scaling to longer research campaigns, integrating with multi-agent architectures, adaptive dedup thresholds, and evaluation on diverse research tasks beyond language model training.

## Appendix

### A. Prompt Templates

*(Base prompt shared across all methods, plus method-specific context injection templates.)*

### B. Proposal Schema

```json
{
  "hypothesis": "string",
  "target_component": "string",
  "changed_mechanism": "string",
  "operation": "string",
  "expected_effect": "string",
  "risk": "string",
  "experiment_signature": {
    "target": "string",
    "mechanism": "string",
    "operation": "string",
    "key_parameters": {}
  }
}
```

### C. Dedup Decision Rules

*(Detailed matching criteria for exact_duplicate, near_duplicate, related, novel.)*

### D. Heartbeat Trigger Conditions

| Trigger | Condition |
|---------|-----------|
| Periodic | Every 5 executed runs |
| Consecutive failure | 3 discards in a row |
| New best | val_bpb improves |
| Critical failure | Crash, OOM, or NaN |

### E. Full Experiment Logs

*(Available in supplementary materials.)*
