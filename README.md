# mini-vLLM

A small LLM inference engine with a paged KV cache, continuous batching,
chunked prefill, prefix caching, and paged attention running on
Qwen2.5-0.5B-Instruct [7]. Built as a learning project to understand the
techniques behind vLLM [1, 11]. It is not a production server.

Citations in brackets refer to [References](#references). Every number cites
the results file it comes from and the GPU it was measured on.

## Contents

0. [Results at a glance](#0-results-at-a-glance)
1. [Serving model and its constraints](#1-serving-model-and-its-constraints)
2. [Memory: block pool, block table, slot mapping](#2-memory-block-pool-block-table-slot-mapping)
3. [Sequence state](#3-sequence-state)
4. [Scheduler](#4-scheduler)
5. [Testing without a GPU](#5-testing-without-a-gpu)
6. [Prefix caching](#6-prefix-caching)
7. [Running a real model](#7-running-a-real-model)
8. [Decode-step performance](#8-decode-step-performance)
9. [Benchmarks](#9-benchmarks)
10. [Limitations and next steps](#10-limitations-and-next-steps)
11. [Running it](#11-running-it)
12. [Project documents](#12-project-documents)
13. [References](#references)

## 0. Results at a glance

Tesla T4, Qwen2.5-0.5B-Instruct fp16, `max_len` 256, 48 requests, seed 0,
3 repeats (median). Source: `results/mini-vllm-results-t4-20261018-113505/main/table.csv`.

At 4 req/s, the engine against the request-level batching baseline (static, `max_batch` 16):

| Metric | Static baseline | Engine |
|---|---|---|
| Throughput (output tok/s) | 227.8 | 232.8 |
| TTFT p50 (s) | 6.37 | 0.56 |
| TTFT p99 (s) | 13.13 | 6.15 |
| TPOT p50 (s) | 0.034 | 0.047 |
| Goodput (req/s meeting TTFT ≤ 2 s and TPOT ≤ 0.1 s) | 0.23 | 1.06 |

- Throughput is about the same. The difference is time to first token: the
  engine admits a request on the next step, while the baseline waits for a
  whole batch to finish.
- The engine's per-token time is higher (0.047 s vs 0.034 s). A likely
  cause, not measured separately: engine decode steps also carry prefill
  chunks from newly admitted requests.
- Prefix caching (128-token shared prefix, 2 req/s): peak KV blocks in use
  fall from 353 to 232 (−34%), and throughput does not change (186.4 vs
  186.4 tok/s). Source: `results/mini-vllm-results-t4-20261018-113505/prefix/aggregated/`.
- Correctness: greedy outputs from sequential, static and engine runs
  (batched and per-sequence attention) are identical in float64. Source:
  `results/mini-vllm-results-t4-20261018-113505/identical_outputs_gate.json`.
- No comparison with vLLM's own performance has been run.

## 1. Serving model and its constraints

**Decode arithmetic intensity.** A decode step emits one token per running
sequence. Each weight matrix is read from GPU memory once per step and used
for one multiply-add per sequence. Work per byte read is proportional to batch
size, so at small batch sizes the step is limited by memory bandwidth, not by
compute [9, 12].

**Batch size is bounded by KV memory.** A sequence's K/V entries are held in
the cache for every token it has computed. A sequence can join a batch only
if the cache has room for its next tokens. Throughput therefore depends on
how many sequences fit in the cache at once [1].

**Two allocation policies and their effect on that bound:**

| Policy | Reservation per sequence | Cache capacity used by a sequence |
|---|---|---|
| Contiguous, reserved at max length | `max_len` slots at admission | Grows to `max_len` regardless of actual length |
| Paged (block size 16) [1] | Blocks allocated on demand | Actual length, rounded up to a block |

Under the contiguous policy, a sequence that finishes at 200 tokens still
holds `max_len` slots until it leaves. Requests that need space are not
admitted (they wait in the queue), so the batch is smaller than the cache
could support. Kwon et al. measure this reservation waste in existing systems
[1, §3]. Contiguous baseline: `minivllm/core/contiguous.py`. Paged allocator:
`minivllm/core/block_pool.py`, `minivllm/core/block_table.py`.

**Static batches fix membership for the batch lifetime.** In the static policy
(`minivllm/core/static_scheduler.py`) a batch runs until its longest sequence
finishes:

- A sequence that finishes early keeps its batch slot, so its position still
  takes part in each step.
- Requests that arrive during the batch wait until it ends. Their queueing
  delay is bounded by the longest sequence, not their own length.

**Continuous batching re-decides membership every step.** This is
iteration-level scheduling from Orca [2]. The scheduler
(`minivllm/core/scheduler.py`, `Scheduler.step()`) frees a finished sequence's
blocks and admits waiting sequences into the next step if blocks are
available. It returns a `SchedulerOutput` (`minivllm/core/scheduler_output.py`),
which the runners execute: `minivllm/runner/fake.py` (cost model, no model) and
`minivllm/runner/real.py` (`RealRunner`, paged attention). The loop that ties
them together is `Engine.step()` in `minivllm/engine.py`.

Tests: `tests/test_p01_block_pool.py`, `tests/test_p04_contiguous.py`,
`tests/test_p06_static_batching.py`, `tests/test_p07_scheduler.py`,
`tests/test_p13_invariants.py`.

## 2. Memory: block pool, block table, slot mapping

The design follows PagedAttention's block table [1, §4.2]: logical blocks per
sequence map to physical blocks in one shared pool.

**BlockPool** (`minivllm/core/block_pool.py`)

- Ids `0..num_blocks-1`. Free ids are in `_free` (list), held ids in `_allocated` (set).
- Invariant: every id is in exactly one of `_free` or `_allocated`.
- `allocate()` pops a free id, O(1). Raises `NoFreeBlocks` when empty.
- `free(id)` raises `ValueError` if the id is out of range or not allocated
  (catches double-free), then returns it, O(1).

**BlockTable** (`minivllm/core/block_table.py`), one per sequence

- Fields: `pool`, `block_size`, `_blocks` (ids in token order), `_num_tokens`.
- Invariant after every operation: `len(_blocks) == ceil(_num_tokens / block_size)`.
- `num_blocks_needed(n) = ceil((num_tokens + n) / block_size) - len(_blocks)`.
- `append_tokens(n)` is all-or-nothing. It checks `pool.num_free` against
  `num_blocks_needed(n)` before allocating. On failure it raises `NoFreeBlocks`
  and changes nothing.
- `free_all()` returns every block to the pool and resets the table.

**Slot mapping** (`minivllm/core/block_table.py`)

- `slot = block_table[pos // block_size] * block_size + pos % block_size`
- `slot_for_position` raises `IndexError` for `pos` outside `[0, len * block_size)`.
- `slot_mapping(start, end)` is the same map for `start..end-1`.
- vLLM uses the same flat slot index when writing K/V into its cache [11].

**Paged vs contiguous**

| Policy | Slots reserved per sequence | Unused slots per sequence |
|---|---|---|
| Contiguous (`minivllm/core/contiguous.py`) | `max_len`, at admission | `max_len - actual_length` |
| Paged | `ceil(length / block_size) * block_size` | at most `block_size - 1` |

Example: 17 tokens, block size 16. Paged holds 2 blocks with 15 unused slots.

Tests: `tests/test_p01_block_pool.py`, `tests/test_p02_slot_mapping.py`,
`tests/test_p03_append_tokens.py`, `tests/test_p04_contiguous.py`.

## 3. Sequence state

`Sequence` (`minivllm/core/sequence.py`) holds one request's progress.

**Fields:** `seq_id`, `prompt_len`, `max_new_tokens`, `arrival_time`,
`num_computed_tokens`, `output_len`, `status` (`SeqStatus`).

**Single source of truth:** `num_computed_tokens` is the only stored progress
field. The other values are derived:

- `num_uncomputed() = prompt_len + output_len - num_computed_tokens`
- `is_prefill() = num_computed_tokens < prompt_len`
- `is_finished() = output_len >= max_new_tokens`

Storing these separately would require every progress update
(`on_tokens_computed`, `preempt_recompute`) to keep them in sync. vLLM's V1
scheduler tracks progress through the same field name, `num_computed_tokens`
[11].

**Status transitions** (checked in `set_status`):

| From | To |
|---|---|
| WAITING | RUNNING |
| RUNNING | PREEMPTED, FINISHED |
| PREEMPTED | RUNNING |

Any other transition raises `ValueError`.

**Operations:**

- `on_tokens_computed(n, sampled)`: advances `num_computed_tokens` by `n`.
  `sampled=True` also increments `output_len`, and is only legal when `n`
  covers all uncomputed tokens.
- `preempt_recompute()`: sets status to PREEMPTED and resets
  `num_computed_tokens` to 0. `output_len` is kept, so the next run
  recomputes `prompt_len + output_len` tokens. Recompute cost grows with
  how far the sequence got.

Tests: `tests/test_p05_sequence.py`.

## 4. Scheduler

`Scheduler(pool, block_size, max_batch, token_budget)` in
`minivllm/core/scheduler.py`.

| Method | Effect |
|---|---|
| `add_request(seq)` | Appends to the waiting queue. |
| `step() -> SchedulerOutput` | Grows running sequences first, then admits waiting ones, then plans tokens. |
| `update(output, sampled) -> list[Sequence]` | Applies results, returns finished sequences, frees their blocks. |

**Admission.** Strict FCFS: admission stops at the first waiting request that
does not fit. It never skips ahead to a smaller request. A request fits when
its block table can append its whole uncomputed prompt and the batch has a
free slot (`max_batch`).

**Token budget** (`split_budget`, P8). Each step computes at most
`token_budget` tokens. Decodes are planned first, one token each. Prefills
get the remainder in arrival order.

**Chunked prefill** (`plan_chunks`, P9). A prefill may take a partial chunk,
`min(uncomputed, remaining budget)`, so a long prompt advances across several
steps while decodes keep their one token per step. Only sequences whose
uncomputed tokens are all scheduled sample a token (`sample_ids`). This is
the stall-free batching idea in Sarathi-Serve [3], also the default in vLLM V1
[11].

**Preemption by recompute** (`choose_victim`, P10). When a running sequence
cannot get a block, the newest running sequence (largest `arrival_time`, ties
broken by larger `seq_id`) is preempted. Its blocks are freed,
`preempt_recompute()` resets its progress, and it goes to the front of the
waiting queue. PagedAttention describes both recompute and swap-to-CPU
preemption [1, §4.5]; only recompute is implemented here.

**Static scheduler** (`minivllm/core/static_scheduler.py`, P6): same
`add_request / step / update` interface; a batch's membership is fixed until
all its sequences finish.

Tests: `tests/test_p06_static_batching.py`, `tests/test_p07_scheduler.py`,
`tests/test_p08_token_budget.py`, `tests/test_p09_chunked_prefill.py`,
`tests/test_p10_preemption.py`.

## 5. Testing without a GPU

**Cost model** (`minivllm/runner/fake.py`, P11). `FakeRunner` charges each
step

```
latency_ms = overhead + b * num_prefill_tokens + c * num_decode_seqs + d * total_context
```

so scheduling policies can be compared on a laptop. The coefficients are
starting guesses, not fitted to a GPU.

**Clocks** (`minivllm/clock.py`). `FakeClock` advances by the cost model;
`WallClock` uses real time. The same engine and metrics code run on both.

**Metrics** (`minivllm/bench/metrics.py`, P12). TTFT, TPOT, ITL and
end-to-end latency (p50/p90/p99), throughput, and goodput (requests per
second meeting TTFT ≤ 2 s and TPOT ≤ 0.1 s; defaults of `summarize`).
Latency is measured from each request's *scheduled* arrival time, not from
when the engine got to it. Measuring from the latter hides queueing delay,
the error Tene calls coordinated omission [10].

**Invariant checker** (`minivllm/core/invariants.py`, P13). `check(scheduler)`
asserts four invariants:

1. Free blocks + blocks owned by all tables == total blocks.
2. No block id is in two tables, or both free and owned.
3. Each running sequence's table covers its `num_computed_tokens`.
4. Waiting and running are disjoint; a sequence is waiting exactly when its
   status is WAITING or PREEMPTED.

A seeded fuzz test runs it after
every step over 10k steps (`tests/test_p13_invariants.py`, marked `slow`).

Tests: `tests/test_p11_cost_model.py`, `tests/test_p12_metrics.py`,
`tests/test_p13_invariants.py`, `tests/test_clock.py`, `tests/test_wall_clock.py`.

## 6. Prefix caching

`minivllm/core/prefix_cache.py`. Hash-based block sharing, as in vLLM's
automatic prefix caching [11, 13]. SGLang's RadixAttention [4] solves the same
problem with a radix tree instead of hashes.

**Chained block hashes** (`block_hashes`, P14).
`hash_i = hash((hash_{i-1}, tokens of block i))`, with parent `0` for the
first block. One hash per full block; a trailing partial block gets none. The
chain makes a block's hash identify its whole prefix, because K/V depend on
every earlier token.

**Refcounted sharing** (`PrefixCache`, P15).

| Operation | Effect |
|---|---|
| `admit(seq_id, token_ids) -> int` | Reuses every cached full block, allocates the rest, returns tokens already cached. All-or-nothing. |
| `mark_computed(seq_id, n)` | Registers a block's hash only after its K/V is computed. |
| `free(seq_id)` | Decrements refcounts; a block is released at 0. |

- Only full blocks are shared, so shared blocks are never written and never
  copied.
- The block holding the last prompt token is always private and recomputed,
  because its logits are needed to sample the first output token.

**LRU of freed blocks** (P16). A block whose refcount reaches 0 keeps its
hash and stays cached. When the pool runs out, the least recently used
cached block is evicted (`_evict_least_recent`).

**Design decisions** (`docs/design-log.md`):

- *Hash after compute.* A block is findable only after its K/V exist. Two
  requests with the same new prefix admitted in the same step therefore do
  not share it.
- *Decode blocks are not cached.* Only prompt blocks are registered. vLLM
  also caches generated blocks, which helps multi-turn chat.

Tests: `tests/test_p14_prefix_hashing.py`, `tests/test_p15_refcounting.py`,
`tests/test_p16_lru_cache.py`, `tests/test_review_prefix_cache.py`.

## 7. Running a real model

Model: Qwen2.5-0.5B-Instruct [7], loaded with Hugging Face Transformers [8].
It uses grouped-query attention [5].

| Component | File | Problem |
|---|---|---|
| Causal attention reference [6] | `minivllm/attention/reference.py` | P17 |
| HF decode loop (oracle) | `minivllm/runner/hf_loop.py` | P18 |
| KV pool: per-layer K/V tensors indexed by slot | `minivllm/attention/kv_pool.py` | P19 |
| Paged attention, one sequence: gather K/V by block table | `minivllm/attention/paged.py` | P20 |
| Packed batch: variable-length sequences in one flat tensor | `minivllm/runner/packed.py` | P21 |
| GQA: query heads share K/V heads | `minivllm/attention/gqa.py` | P22 |
| Backend registered as an HF attention function | `minivllm/attention/backend.py` | P23 |
| Batched decode attention, one call per layer | `minivllm/attention/batched.py` | P23b |
| KV pool sizing from free GPU memory | `minivllm/runner/sizing.py` | P24 |
| Runner: `RealRunner.forward` | `minivllm/runner/real.py` | — |

- The attention is written in PyTorch ops, not a fused kernel. vLLM uses
  custom CUDA kernels and FlashAttention [14].
- Prefill computes `lm_head` only on rows that sample a token
  (`sample_rows`, `docs/fix-log.md` #15).
- **Sizing check.** Predicted pool bytes 6,428,688,384, measured peak
  6,429,868,032 (ratio 1.0002), T4, `kv_memory_fraction` 0.5. Source:
  `results/mini-vllm-results-t4-20261018-113505/sizing.json`.
- **Agreement with HF `generate`, fp16, T4.** Teacher-forced top-1 agreement
  0.996 over 1,805 positions (16 requests). Free-running top-1 agreement
  0.729: once one token differs, the rest of that sequence diverges (6 of
  16 requests diverge, `first_divergence`). Source: `results/mini-vllm-results-t4-20261018-113505/agreement.json`.
  The exact-match gate uses float64 (section 0).
- The HF baselines set `repetition_penalty=1.0`. The Instruct checkpoint's
  generation config sets a penalty, which would otherwise change greedy
  output (`minivllm/bench/baselines.py`, `docs/design-log.md`).

Tests: `tests/test_p17_causal_attention.py` to `tests/test_p24_kv_sizing.py`,
`tests/test_p23b_batched.py`, `tests/test_p23b_wiring.py`,
`tests/test_identical_gate.py`.

## 8. Decode-step performance

Source: `docs/perf-diagnosis.md`, RTX 3050 Laptop (4 GB), batch 32, fp16.
The first T4 run (`results/t4-2026-10-15-before-fix/`, commit `cd06f22`)
showed the engine's decode step at 6.5× an HF forward on the same batch.

**Causes, ranked by measured cost:**

1. A per-sequence, per-layer Python loop in the paged backend (CPU-bound).
2. Per-layer slot rebuild and host-to-device copy, each with a sync.
3. Per-sequence `int(argmax)` sampling, one sync each.

**Fixes** (`docs/fix-log.md` #10–14): one slot tensor and one copy per step,
batched sampling, no device-side range checks in `KVPool.write`, batched
decode attention (P23b), and NaN-safe masking for padded rows.

| Measure, batch 32 | Before (`cd06f22`) | After (`4d809fd`) |
|---|---|---|
| Step time / HF forward | 12.43× | 1.72× |
| Synchronizing calls per step | 851 | 3 |
| Kernel launches per step (profiled) | 8,859 | 1,485 |
| Throughput, batch 1 / 8 / 32 (tok/s) | 7.3 / 21.4 / 27.0 | 7.2 / 54.0 / 209.8 |

Run-to-run noise on the laptop is ±15–20%, so the ratios are the signal and
absolute times are approximate. At batch 1 the engine is still 1.5× HF,
about 50 ms of fixed per-step cost.

## 9. Benchmarks

**Workload** (`minivllm/bench/workload.py`). Poisson arrivals, seeded.
Prompt and output lengths are lognormal, fitted to the first human/assistant
pair of 58,778 ShareGPT conversations [15] tokenized with the Qwen2.5
tokenizer (prompt μ 3.835, σ 1.750; output μ 5.184, σ 1.161), clipped at
`max_len`. Provenance and a refit: `docs/sharegpt-fit.md`,
`results/sharegpt/fit.json`.

**Systems** (`minivllm/bench/baselines.py`):

| System | Policy |
|---|---|
| `sequential` | HF `generate`, one request at a time, arrival order |
| `static` | Request-level batching: groups of `max_batch` in arrival order; a batch starts when its last request has arrived, pads prompts on the left, and ends with its longest output |
| `engine` | This engine: continuous batching, token budget 512, `max_batch` 16 |

EOS is suppressed until `output_len` (`min_new_tokens`), so every system
emits the same tokens (7,015 per run).

**Main sweep**, T4, from `main/table.csv` (output tok/s, TTFT p50 in s):

| Rate (req/s) | Sequential | Static | Engine | Static TTFT p50 | Engine TTFT p50 |
|---|---|---|---|---|---|
| 0.5 | 29.0 | 61.9 | 62.2 | 15.14 | 0.08 |
| 1.0 | — | 115.5 | 113.0 | 7.59 | 0.08 |
| 2.0 | — | 195.1 | 187.8 | 4.77 | 0.08 |
| 4.0 | — | 227.8 | 232.8 | 6.37 | 0.56 |

**Preemption vs pool size**, T4, 8 req/s, from `preemption/pool*/engine_rate8.json`:

| Pool (blocks) | Preemptions | Throughput (tok/s) | TTFT p99 (s) |
|---|---|---|---|
| 32 | 45 | 360.1 | 12.02 |
| 64 | 39 | 634.6 | 3.49 |
| 128 | 12 | 836.0 | 0.69 |
| 256 | 0 | 880.6 | 0.03 |

Preemptions fall more slowly with pool size than expected. Admission only
checks the prompt, so running sequences then drain the pool while decoding
(*admission thrash*, `docs/design-log.md`). vLLM V0 mitigates this with a
free-block watermark at admission [11]; not implemented here.

All T4 paths are relative to `results/mini-vllm-results-t4-20261018-113505/`
(commit `e8069de`, torch 2.11.0+cu130, 3 repeats, median with min–max
in the files). Plots are in each subfolder's `plots/`.

**What these numbers do not show:** behaviour above 4 req/s on the main
sweep, sequences longer than 256 tokens, larger models, multi-GPU, or
anything relative to vLLM itself.

## 10. Limitations and next steps

- Attention is PyTorch ops, not a fused kernel. Next: a Triton/CUDA paged
  kernel or FlashAttention-style decode [14].
- Per-step Python overhead is about 50 ms at batch 1 (section 8). CUDA graphs
  would remove launch overhead.
- Preemption is recompute only. Swap-to-CPU [1] is not implemented.
- No admission watermark (section 9).
- Prefix caching covers prompt blocks only.
- fp16 outputs with prefix caching are not bit-identical to runs without it,
  likely because batch composition changes (`docs/fix-log.md`, open items).
- Not implemented: speculative decoding [16], sampling beyond greedy, an
  HTTP server, tensor parallelism.
- The cost-model coefficients are not yet fitted to measured steps, and the
  vLLM comparison (P26) has not been run.

## 11. Running it

```
pip install torch transformers numpy matplotlib pytest
pytest -m "not slow"     # fast suite, CPU
pytest                   # includes the 10k-step invariant fuzz
```

Last recorded full run: 375 passed, 3 skipped (`docs/progress.md`). The
skipped tests need CUDA or `MINIVLLM_REAL_MODEL`.

GPU checks and the benchmark sweep: `colab/mini_vllm_gpu_checks.ipynb`
(T4 on Colab; `max_len` and rates are set in its `CONFIG`).
Local scripts: `scripts/gpu_checks_3050.py`, `scripts/profile_step.py`,
`scripts/prefix_diagnostics.py`, `scripts/fit_sharegpt.py`.

## 12. Project documents

| File | Contents |
|---|---|
| `docs/plan.md` | Project plan and the 26 problems |
| `docs/phase1-memory.md` … `docs/phase5-bench.md` | Problem specs per phase |
| `docs/design-log.md` | Design decisions and findings |
| `docs/fix-log.md` | Bugs found in review and their fixes |
| `docs/perf-diagnosis.md` | Decode-step profiling, before and after |
| `docs/sharegpt-fit.md` | Workload length fit and provenance |
| `AUTHORSHIP.md` | Which parts were written by whom |

## References

1. W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez,
   H. Zhang, I. Stoica. *Efficient Memory Management for Large Language Model
   Serving with PagedAttention.* SOSP 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
2. G.-I. Yu, J. S. Jeong, G.-W. Kim, S. Kim, B.-G. Chun. *Orca: A Distributed
   Serving System for Transformer-Based Generative Models.* OSDI 2022.
   [USENIX](https://www.usenix.org/conference/osdi22/presentation/yu)
3. A. Agrawal et al. *Taming Throughput-Latency Tradeoff in LLM Inference with
   Sarathi-Serve.* OSDI 2024. [arXiv:2403.02310](https://arxiv.org/abs/2403.02310)
4. L. Zheng et al. *SGLang: Efficient Execution of Structured Language Model
   Programs.* NeurIPS 2024. [arXiv:2312.07104](https://arxiv.org/abs/2312.07104)
5. J. Ainslie et al. *GQA: Training Generalized Multi-Query Transformer Models
   from Multi-Head Checkpoints.* EMNLP 2023. [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
6. A. Vaswani et al. *Attention Is All You Need.* NeurIPS 2017.
   [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
7. Qwen Team. *Qwen2.5 Technical Report.* 2024.
   [arXiv:2412.15115](https://arxiv.org/abs/2412.15115). Model:
   [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
8. Hugging Face Transformers. [github.com/huggingface/transformers](https://github.com/huggingface/transformers)
9. S. Williams, A. Waterman, D. Patterson. *Roofline: An Insightful Visual
   Performance Model for Multicore Architectures.* CACM 52(4), 2009.
10. G. Tene. *How NOT to Measure Latency.* Talk, 2015 (coordinated omission).
11. vLLM project. [github.com/vllm-project/vllm](https://github.com/vllm-project/vllm),
    docs at [docs.vllm.ai](https://docs.vllm.ai)
12. R. Pope et al. *Efficiently Scaling Transformer Inference.* MLSys 2023.
    [arXiv:2211.05102](https://arxiv.org/abs/2211.05102)
13. vLLM docs. *Automatic Prefix Caching* (design).
    [docs.vllm.ai](https://docs.vllm.ai)
14. T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré. *FlashAttention: Fast and
    Memory-Efficient Exact Attention with IO-Awareness.* NeurIPS 2022.
    [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)
15. ShareGPT dataset, `anon8231489123/ShareGPT_Vicuna_unfiltered`,
    file `ShareGPT_V3_unfiltered_cleaned_split.json`.
    [Hugging Face](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered)
16. Y. Leviathan, M. Kalman, Y. Matias. *Fast Inference from Transformers via
    Speculative Decoding.* ICML 2023. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192)
