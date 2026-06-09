# Research Decisions Log

This document records key design decisions, constraints, and rationale established during the planning phase of the paper.

## Paper Positioning

- **Type**: Small research paper for submission (arXiv / workshop style, English)
- **Core claim**: External harness control strategies improve the stability and efficiency of AutoResearch loops, not that we invented a new agent
- **Tone**: Exploratory study with restrained conclusions; prove harness improves process metrics, not "significantly advances autonomous research"

## Research Questions

- RQ1: Does memory retrieval reduce repeated failed attempts?
- RQ2: Does experiment deduplication reduce redundant GPU usage?
- RQ3: Does periodic heartbeat summarization improve long-term exploration direction?
- RQ4: Does the combination of all three achieve better best val_bpb and higher efficiency under fixed budget?

## Hardware and Budget

| Resource | Decision | Rationale |
|----------|----------|-----------|
| Primary GPU | RTX 4090D | All formal experiment results use this single GPU |
| Secondary GPU | RTX 3070 | Pilot, debugging, prompt/schema testing only; never enters main results |
| Total budget | 12.5 GPU hours | Realistic for exploratory study |

**Budget allocation**:
- Pilot: ~0.83 GPU hours (Baseline 5 runs + Full Harness 5 runs)
- Formal: 10 GPU hours (5 methods x 2 seeds x 12 runs x 5 min)
- Buffer: ~1.5 GPU hours (crashes, environment issues, reruns)

**Why not mix GPUs**: AutoResearch uses fixed 5-minute training. Different GPUs process different token counts in the same time, producing incomparable val_bpb. Mixing would pollute results.

## Agent Model

| Setting | Value |
|---------|-------|
| Model | DeepSeek-V4-Flash |
| Temperature | 0.2 or 0.3 |
| Output format | JSON proposal + unified diff |
| Role in paper | Fixed experimental condition, not a contribution |

**Key pilot checks before formal experiments**:
1. JSON proposal parsing success rate >= 90%
2. Patch application success rate >= 70%
3. Non-idea-related training startup failure rate <= 20%
4. Log parsing success rate >= 95%
5. Agent understands val_bpb lower = better
6. Agent does not make nonsensical large rewrites

If pilot performance is mediocre, do NOT switch models. The paper's goal is harness strategy evaluation, not strongest-agent pursuit.

## Experimental Design

### Five compared methods

| Method | Memory | Dedup | Heartbeat |
|--------|:------:|:-----:|:---------:|
| Baseline | - | - | - |
| +Memory | yes | - | - |
| +Dedup | - | yes | - |
| +Heartbeat | - | - | yes |
| Full Harness | yes | yes | yes |

### Formal experiment scale

```
5 methods x 2 seeds x 12 executed runs x 5 min = 600 min = 10 GPU hours
```

This is an exploratory scale. Conclusions must be written with appropriate restraint—no claims of statistical significance with 2 seeds.

### Two-phase proposal flow (critical design choice)

Every method uses this flow:
1. Agent generates experiment proposal JSON (hypothesis, target, mechanism, signature)
2. Harness checks memory / dedup / heartbeat (method-dependent)
3. Only after passing checks does the agent generate code diff

This separation is essential—dedup cannot work if the agent directly writes code without a structured proposal step.

## Fairness Controls

All methods must share:
- Same initial train.py
- Same prepare.py data and tokenizer
- Same LLM model and temperature
- Same base prompt template (only harness-injected context differs)
- Same acceptance rule (val_bpb improvement only)
- Same training budget (5 min per run)
- Same sandbox execution environment

**Baseline is not artificially weak**: it receives the last 5 rounds of brief log summaries. Full Harness receives structured memory + heartbeat, but total context tokens should be approximately comparable.

**Dedup fairness**: Rejected proposals count toward token cost but not toward executed training runs. Paper reports both proposal-level and execution-level metrics.

## Metrics

### Performance metrics (paper's secondary selling point)
- best_val_bpb_after_N_runs
- best_so_far_AUC (area under best-so-far curve)
- time_to_first_improvement

### Process metrics (paper's primary selling point)
- duplicate_proposal_rate
- invalid_diff_rate
- crash_rate (OOM, NaN, timeout)
- accepted_improvement_ratio
- repeated_failed_idea_count
- gpu_minutes_per_keep
- token_cost_per_keep

**Important**: Even if best val_bpb improvement is marginal, the paper can still succeed by demonstrating clear improvements in process metrics.

## Paper Framing

### What to write

> We use the original Karpathy AutoResearch codebase and task structure, but run a budget-constrained reproduction on a single RTX 4090D.

> Original task structure, fixed 5-minute training loop, same train.py-only modification constraint, evaluated under a 4090D compute budget.

### What NOT to write

- "We fully reproduce the original H100 AutoResearch results"
- "Full Harness significantly advances autonomous research capability"
- "DeepSeek-V4-Flash is the optimal agent for autonomous research"

### Recommended conclusion tone (if results are positive)

> Full Harness reduces redundant exploration and invalid modifications under fixed training budgets, and achieves competitive or better best-so-far val_bpb in most episodes. Results suggest that externalized experiment state management is an important complement to AutoResearch-style systems.

### Recommended conclusion tone (if val_bpb gain is marginal but process metrics improve)

> Although Full Harness shows limited advantage in final val_bpb, it substantially reduces duplicate proposals, invalid diffs, and crash rate, demonstrating that harness control strategies primarily improve the stability and cost-efficiency of autonomous research loops.

## arXiv vs Chinese Journal

| Dimension | arXiv | Chinese Journal |
|-----------|-------|-----------------|
| Review | None (preprint) | Peer-reviewed |
| Speed | Immediate | Months |
| Language | English | Chinese |
| Visibility | International | Domestic |
| Suitability for this topic | Good (new engineering direction) | Mixed (depends on journal's openness to agent/system papers) |

**Decision**: Write in English, arXiv/workshop style first. Can be rewritten for Chinese journal later if needed.

## Compatibility Note

If the original AutoResearch code has compatibility issues on 4090D (e.g., Flash Attention 3 kernel requires Hopper), a unified compatibility patch must be applied BEFORE all experiments begin—no method-specific fixes allowed.

## Next Steps (as of planning phase)

1. Write English paper skeleton (Introduction, Method, Experimental Design, Expected Metrics) — DONE: `paper_skeleton.md`
2. Run pilot on 3070 to validate prompt/schema stability
3. Fix any prompt issues revealed by pilot
4. Run formal experiments on 4090D
5. Fill in Results and Case Studies
6. Write Discussion and Conclusion
