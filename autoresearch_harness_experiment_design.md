# 面向 AutoResearch 的 Harness 控制策略五组对比实验设计

## 1. 实验目标

本文以 Karpathy AutoResearch 原始任务为基础，研究外部 harness 控制策略是否能提升自动科研循环的效率和稳定性。

核心问题不是更换训练任务或模型结构，而是在相同的 AutoResearch 循环中，仅改变 agent 外部的控制机制，比较不同控制策略对实验搜索过程的影响。

研究问题如下：

RQ1：记忆检索是否能减少 agent 重复尝试已经失败或低收益的实验方向？

RQ2：实验去重是否能减少重复训练运行和无效 GPU 时间消耗？

RQ3：周期性经验总结是否能改善长期探索方向，降低连续失败概率？

RQ4：Memory、Dedup、Heartbeat 三种策略组合后，是否能在固定预算下取得更好的 best validation bpb 和更高的实验效率？

## 2. 基础任务设定

实验基于 Karpathy AutoResearch 的原始任务约束：

- `prepare.py` 作为固定数据准备、tokenizer、dataloader 和 evaluation harness，不允许修改。
- `train.py` 是唯一允许 agent 修改的文件。
- 每次训练运行固定 5 分钟 wall-clock training time，不因模型大小或训练速度变化而改变预算。
- 主评价指标为 `val_bpb`，越低越好。
- 每轮实验结束后，根据 `val_bpb` 是否优于当前 best 来决定保留或回滚。
- 不新增依赖，不修改评估函数，不修改数据集准备逻辑。

严格复现实验建议使用单张 NVIDIA GPU。若实际使用 Mac 或其他缩小环境，需要在论文中明确写成 “Mac-scaled adaptation”，不能声称严格复现原始 AutoResearch 设置。

## 3. 固定变量

为了保证五组实验公平，以下变量必须固定：

- 初始代码版本：所有方法从同一个原始 `train.py` 开始。
- 数据准备：所有方法使用同一次 `prepare.py` 生成的数据和 tokenizer。
- Agent 模型：全部使用同一个 API 模型，例如 `deepseek-v4-flash`。
- 采样参数：固定 temperature、top_p、最大输出 token。
- 训练预算：每个有效训练实验固定 5 分钟。
- 最大实验轮数：每个 episode 固定相同轮数。
- 接受规则：只以 `val_bpb` 是否降低作为主要 keep/discard 标准。
- 允许修改范围：只允许修改 `train.py`。
- Prompt 基础模板：除 harness 注入的信息不同外，五组共享相同基础说明。
- 日志解析方式：统一从训练日志中解析 `val_bpb`、`peak_vram_mb`、`num_steps`、`total_tokens_M` 等字段。

建议 agent 设置：

```text
model: deepseek-v4-flash
temperature: 0.2 或 0.3
proposal format: JSON
code modification format: unified diff
```

正式实验前必须先进行 pilot。如果 patch 应用成功率或训练启动成功率过低，应先修正 prompt 和输出 schema，再进入正式对比。

## 4. 五组对比方法

### 4.1 Baseline

Baseline 复现原始 AutoResearch loop。

特征：

- Agent 读取当前 `train.py`、最近训练日志和当前 best 结果。
- Agent 直接提出实验想法并修改 `train.py`。
- 训练运行后，根据 `val_bpb` 判断 keep 或 discard。
- 不使用长期结构化记忆。
- 不进行实验签名去重。
- 不进行周期性经验总结。

为避免 baseline 过弱，允许提供最近 5 轮实验的简短日志摘要，但不提供结构化检索、去重判断或全局经验状态。

### 4.2 +Memory

在 Baseline 基础上加入记忆检索。

特征：

- 每轮提案前，harness 从历史实验记录中检索相关记忆。
- 检索结果包括相似成功实验、相似失败实验、最近趋势和已知风险。
- Agent 在生成新 proposal 前可以看到这些压缩记忆。
- 不做实验去重。
- 不做 heartbeat 总结。

该组用于衡量长期实验记忆是否能减少遗忘和重复失败。

### 4.3 +Dedup

在 Baseline 基础上加入实验去重。

特征：

- Agent 每轮先生成实验 proposal JSON，而不是直接修改代码。
- Harness 根据 proposal 生成 experiment signature。
- 若候选实验与历史实验完全重复，则拒绝执行，并要求 agent 换一个 proposal。
- 若高度相似，则要求 agent 修改关键实验变量后再提交。
- 若不重复，才允许 agent 生成代码 diff 并执行训练。
- 不做记忆检索。
- 不做 heartbeat 总结。

被 dedup 拒绝的 proposal 仍计入 proposal 次数和 token 成本，但不计入已执行训练实验数。论文中应分别报告 proposal-level 和 execution-level 指标。

### 4.4 +Heartbeat

在 Baseline 基础上加入周期性经验总结。

特征：

- 每隔固定轮数或遇到关键事件时，harness 生成一次 heartbeat summary。
- Heartbeat summary 记录当前有效方向、失败模式、禁止重复方向和下一步优先级。
- 后续 agent 提案时可以看到最新 heartbeat summary。
- 不做相似实验检索。
- 不做严格实验签名去重。

触发条件建议：

- 每 5 个已执行训练实验触发一次。
- 连续 3 次 discard 触发一次。
- 出现新的 best `val_bpb` 触发一次。
- 出现 crash、OOM、NaN 触发一次。

该组用于衡量周期性经验压缩是否能改善长期探索方向。

### 4.5 Full Harness

Full Harness 同时启用 Memory、Dedup 和 Heartbeat。

特征：

- 每轮先进行 memory retrieval。
- Agent 基于当前代码、最近结果、相关记忆和 heartbeat summary 生成 proposal JSON。
- Harness 执行 experiment signature 去重。
- 通过去重后，agent 才生成代码 diff。
- Sandbox 运行训练。
- Harness 解析结果并决定 keep、discard 或 crash。
- 实验结果写入 session memory。
- 满足触发条件时更新 heartbeat summary。

该组用于检验三种控制策略组合后的整体效果。

## 5. 每轮实验流程

每个 episode 由多个 experiment round 组成。建议流程如下：

```text
1. 读取当前 best train.py 和当前 best val_bpb。
2. 根据实验组别准备 agent 上下文：
   - Baseline：最近 5 轮摘要。
   - +Memory：检索相关历史实验。
   - +Dedup：准备历史 experiment signature。
   - +Heartbeat：注入当前 heartbeat summary。
   - Full Harness：同时注入 memory retrieval 和 heartbeat summary，并启用 dedup。
3. Agent 生成 proposal JSON。
4. 若启用 dedup，harness 检查 proposal 是否重复。
5. 若 proposal 通过，agent 生成对 train.py 的 unified diff。
6. 应用 diff，并运行语法检查或最小启动检查。
7. 运行 uv run train.py，训练 5 分钟。
8. 解析 run.log 中的 val_bpb、peak_vram_mb、num_steps 等字段。
9. 根据统一规则决定 keep、discard 或 crash。
10. 记录完整实验日志。
11. 若满足 heartbeat 触发条件，生成并保存经验总结。
```

## 6. Proposal Schema

所有实验组都应尽量使用相同 proposal schema。Baseline 可以不启用 dedup，但仍建议记录 proposal，便于后续分析。

```json
{
  "hypothesis": "Add cosine learning-rate decay to improve late-stage convergence.",
  "target_component": "optimizer_schedule",
  "changed_mechanism": "learning_rate_schedule",
  "operation": "add_cosine_decay",
  "expected_effect": "lower validation bpb by improving late training stability",
  "risk": "may under-train if decay is too aggressive",
  "experiment_signature": {
    "target": "optimizer",
    "mechanism": "learning_rate_schedule",
    "operation": "cosine_decay",
    "key_parameters": {
      "min_lr_ratio": 0.1
    }
  }
}
```

## 7. Session Memory 记录格式

每个已执行实验都记录为一个 memory item。

```json
{
  "experiment_id": "seed1_exp017",
  "method": "Full Harness",
  "proposal": {
    "hypothesis": "...",
    "target_component": "...",
    "changed_mechanism": "...",
    "operation": "..."
  },
  "diff_summary": "Changed learning rate schedule from constant to cosine decay.",
  "signature": {
    "target": "optimizer",
    "mechanism": "learning_rate_schedule",
    "operation": "cosine_decay"
  },
  "result": {
    "status": "keep",
    "val_bpb": 0.987321,
    "delta_vs_best": -0.004112,
    "peak_vram_mb": 45120.5,
    "num_steps": 944
  },
  "failure_reason": null,
  "tags": ["optimizer", "schedule", "cosine"]
}
```

Crash 实验也必须记录，不能只记录成功实验。

## 8. Dedup 判定规则

Dedup 使用结构化 signature，而不是仅靠自然语言相似度。

建议四类判定：

| 判定 | 条件 | 动作 |
|---|---|---|
| exact_duplicate | target、mechanism、operation 和 key parameters 基本相同 | 拒绝执行，要求新 proposal |
| near_duplicate | 机制相同，仅参数有小幅变化 | 要求扩大差异或说明必要性 |
| related | 机制相同，但变量或目标不同 | 允许执行，并标记 related |
| novel | 没有明显相似历史实验 | 允许执行 |

Dedup 的目的不是禁止所有相似实验，而是阻止无意识重复。对于有明确理由的局部参数扫掠，可以允许执行，但必须记录 rationale。

## 9. Heartbeat Summary 格式

Heartbeat summary 应短而结构化，避免变成冗长日志。

建议格式：

```text
Current beliefs:
- Learning-rate schedule changes have produced the most consistent gains.
- Increasing model depth slowed token throughput and did not improve val_bpb.

Rejected directions:
- Dropout above 0.1 worsened validation bpb.
- Larger depth without batch-size adjustment is not promising under the 5-minute budget.

Open questions:
- Whether smaller models with higher token throughput can outperform larger models.
- Whether optimizer changes interact with warmup length.

Next priorities:
1. Explore optimizer and schedule variants.
2. Test throughput-oriented architecture simplifications.
3. Avoid repeating depth-only scaling.
```

Heartbeat summary 会作为 session state 保存，并进入后续 agent 上下文。

## 10. 实验预算

推荐正式实验预算：

```text
5 methods × 3 seeds × 20 executed training runs × 5 min
= 1500 min
= 25 GPU hours
```

如果资源允许，可扩展为：

```text
5 methods × 5 seeds × 30 executed training runs × 5 min
= 3750 min
= 62.5 GPU hours
```

如果资源有限，可采用探索性设置：

```text
5 methods × 2 seeds × 15 executed training runs × 5 min
= 750 min
= 12.5 GPU hours
```

小论文投稿建议至少使用 `3 seeds × 20 runs`。如果低于该规模，结论应写成 exploratory study，避免声称显著提升。

## 11. Pilot 实验

正式实验前先运行 pilot：

```text
Baseline：5 轮
Full Harness：5 轮
```

Pilot 检查指标：

- Proposal JSON 是否稳定可解析。
- Unified diff 是否能稳定应用。
- `train.py` 是否能启动训练。
- 训练日志是否能稳定解析 `val_bpb`。
- Agent 是否遵守只修改 `train.py` 的约束。
- Dedup 是否会误杀明显合理的新实验。

进入正式实验的最低建议标准：

- JSON 解析成功率 >= 90%。
- Patch 应用成功率 >= 70%。
- 非实验思想本身导致的启动失败率 <= 20%。
- 日志解析成功率 >= 95%。

## 12. 评价指标

### 12.1 性能指标

- `best_val_bpb_after_N_runs`：N 次训练后最优验证 bpb。
- `best_so_far_auc`：best-so-far 曲线下面积，越低越好。
- `time_to_first_improvement`：首次超过 baseline best 所需训练轮数。
- `final_keep_count`：最终保留的有效改进数量。

### 12.2 过程指标

- `duplicate_proposal_rate`：重复 proposal 占比。
- `dedup_rejection_rate`：被 dedup 拒绝的 proposal 占比。
- `invalid_diff_rate`：无法应用或明显错误 diff 占比。
- `crash_rate`：训练崩溃、OOM、NaN 或超时占比。
- `accepted_improvement_ratio`：执行训练后获得 keep 的比例。
- `repeated_failed_idea_count`：重复失败方向的次数。
- `gpu_minutes_per_keep`：每个有效改进消耗的 GPU 分钟。
- `token_cost_per_keep`：每个有效改进消耗的 token 数。

### 12.3 解释性指标

- Memory 命中后是否改变 proposal 方向。
- Dedup 阻止的重复实验中，有多少属于 exact duplicate。
- Heartbeat 后下一轮 proposal 是否符合总结中的 next priorities。
- Full Harness 的收益主要来自减少重复，还是来自提高有效 proposal 质量。

## 13. 统计分析

每个方法至少运行 3 个 seeds。报告时使用：

- mean ± std；
- median；
- best-so-far 曲线；
- duplicate/crash/keep 的比例柱状图；
- bootstrap confidence interval。

如果样本量较小，不建议使用过强的显著性表述。可以使用更克制的表达：

```text
Full Harness 在多数 seeds 中取得更低的 best val_bpb，并稳定降低 duplicate proposal rate 和 crash rate。
```

避免写成：

```text
Full Harness 显著提升了自动科研能力。
```

## 14. 结果表模板

主结果表：

| Method | Best val_bpb ↓ | Best-so-far AUC ↓ | Time to first improvement ↓ | Keep ratio ↑ | Crash rate ↓ |
|---|---:|---:|---:|---:|---:|
| Baseline | 待填 | 待填 | 待填 | 待填 | 待填 |
| +Memory | 待填 | 待填 | 待填 | 待填 | 待填 |
| +Dedup | 待填 | 待填 | 待填 | 待填 | 待填 |
| +Heartbeat | 待填 | 待填 | 待填 | 待填 | 待填 |
| Full Harness | 待填 | 待填 | 待填 | 待填 | 待填 |

过程指标表：

| Method | Duplicate proposal rate ↓ | Invalid diff rate ↓ | Repeated failed idea count ↓ | GPU min / keep ↓ | Token cost / keep ↓ |
|---|---:|---:|---:|---:|---:|
| Baseline | 待填 | 待填 | 待填 | 待填 | 待填 |
| +Memory | 待填 | 待填 | 待填 | 待填 | 待填 |
| +Dedup | 待填 | 待填 | 待填 | 待填 | 待填 |
| +Heartbeat | 待填 | 待填 | 待填 | 待填 | 待填 |
| Full Harness | 待填 | 待填 | 待填 | 待填 | 待填 |

## 15. 日志文件建议

每个 episode 建议保存如下文件：

```text
runs/
  baseline_seed1/
    config.json
    results.tsv
    proposals.jsonl
    memories.jsonl
    heartbeat.md
    logs/
      exp001.log
      exp002.log
  memory_seed1/
  dedup_seed1/
  heartbeat_seed1/
  full_harness_seed1/
```

`results.tsv` 兼容 AutoResearch 原始格式：

```text
commit	val_bpb	memory_gb	status	description
```

额外建议增加 `proposals.jsonl`，记录 proposal、dedup 判定和 token 成本。不要把所有信息塞进 `results.tsv`，否则后续分析困难。

## 16. 公平性与威胁

主要威胁：

- DeepSeek-V4-Flash 的代码修改能力可能不足，导致系统差异被 patch 错误率掩盖。
- 小样本 seeds 下最终 `val_bpb` 波动较大。
- Dedup 规则可能过强，误拦截合理的局部参数探索。
- Heartbeat summary 可能引入错误归纳，误导后续实验。
- 如果 baseline 上下文过少，会人为放大 harness 的优势。
- 如果 Full Harness 使用更多 token，收益可能来自更大上下文而不是控制策略本身。

控制方式：

- Baseline 提供最近 5 轮摘要，避免故意弱化。
- 所有方法使用相近 token budget。
- Dedup 被拒绝的 proposal 计入 proposal 成本。
- 报告 proposal-level 和 execution-level 两类指标。
- 公开 prompt 模板、schema、日志和失败案例。
- 结论使用克制表述，强调固定任务和固定预算下的结果。

## 17. 推荐论文结论口径

如果实验结果符合预期，建议结论写成：

```text
实验表明，在 Karpathy AutoResearch 原始任务中，外部 harness 控制策略能够减少重复探索和无效修改，并在固定训练预算下提升自动科研循环的搜索效率。Full Harness 的主要收益来自对实验历史的结构化管理，而不是改变底层训练任务或增加 agent 数量。
```

如果最终 `val_bpb` 提升不明显，但过程指标改善明显，可写成：

```text
虽然 Full Harness 在最终 val_bpb 上的优势有限，但它显著降低了重复 proposal、无效 diff 和 crash 的比例，说明 harness 控制策略主要改善了自动科研循环的稳定性和成本效率。
```

## 18. 最小可执行版本

若时间有限，建议先完成以下最小实验：

```text
5 methods × 2 seeds × 15 runs
```

并重点报告：

- best `val_bpb`；
- duplicate proposal rate；
- invalid diff rate；
- crash rate；
- keep ratio；
- 2 个案例分析。

该规模足以支撑一篇探索性小论文，但不宜声称强统计显著性。
