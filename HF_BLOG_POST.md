# How I made it possible to pre-train a 1.11B LLM on a 6 GB Laptop GPU

[DOI 10.5281/zenodo.22725431](https://zenodo.org/records/22725431)

[30 min run video of a 1b param llm pretrain on the laptop](https://youtu.be/8m0Hwrzfmaw?si=bDE6Gen5Sey_2wNg)

**Laptop Specs**

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU — 6141 MiB VRAM, 20 SMs, compute cap 8.9 (Ada Lovelace), power-limited to 120 W |
| Measured peak bf16 GEMM | 25.6 TFLOP/s (measured, not a spec-sheet number) |
| CPU | AMD Ryzen 7 7840HS |
| System RAM | 15.29 GB usable (2x8GB DDR5-5600, dual channel) |
| OS | Windows 11 Home, build 10.0.26200 (WDDM, not Linux) |
| PyTorch | 2.12.1+cu126 |

This is a power-limited laptop GPU on Windows with notably tight system RAM relative to its VRAM. Don't assume these numbers transfer to a desktop RTX 4050, a different OS, or more system RAM without re-measuring.

**Every real measurement in this project, chronological, at a glance**

Every row is a real measured number, not a guess — wins and rejected ideas both. "Before/After or Verdict" is what changed or why it died. Full detail and citations for every row are in the repo's `docs/state.md`.

| Date | What was tried | Before | After / Verdict |
|---|---|---|---|
| 2026-07-12 | Vanilla full AdamW VRAM cost measured | — | 16.8 bytes/param — 1B needs ~16.8GB, 3x over this 6GB card |
| 2026-07-12 | Block-coordinate-descent, BCD | 268M: 6.9GiB; 1.04B: hard OOM | 268M: 4.2GiB (-39%); 1.04B: **runs** (bench used an 8,000-word vocab, not the real 50,257; see next row) |
| 2026-07-12 | Grad-checkpoint stacked on BCD | 1.04B still spilling past 6GB | 4.6GiB peak, clean fit, no spill — **refuted 2026-08-07**: with the real vocab the model is 1.21B and reserves 7.28 GiB, so it spills |
| 2026-07-24 | Audit double-copy OOM found | looked like BCD itself failing | root cause found, fixed, skipped under BCD — **recurred 2026-10-24 with BCD off, same bug class** |
| 2026-07-24 | BCD stacked with `torch.compile` | hoped it would help | 6.73 vs 4.41 s/step — **slower**, recompiles every block switch |
| 2026-08-02 | Mixture-of-Experts FFN | dense baseline | -11.8% loss but 1.91x compute cost — **rejected** |
| 2026-08-03 | GHOST phase-transition detector | claimed real phase transitions | 0 real transitions found; fires on pure noise too — **rejected** |
| 2026-08-03 | GHOST weight extrapolator | — | **worse than doing nothing — rejected** |
| 2026-08-06 | Padding-free packing | 1x, padded | **5.17x cheaper** per real token, grounded-QA |
| 2026-08-07 | Packing re-gate on OASST | 5.17x on grounded-QA | win shrinks to **1.45x** on longer conversations |
| 2026-08-09 | Dynamic phase-aware LR | fixed cosine, 4.3374 held-out | +0.30 nats, but correct constant LR beats it by 0.108 — **"method does not work"** |
| 2026-08-09 | Prodigy parameter-free LR | hand-tuned Muon | FT: Prodigy wins by 0.178. Pretrain: Muon wins by 0.068 — split by regime |
| 2026-08-10 | RAG, BM25 top-k retrieval | closed-book 0.0% | **22.5%** at top-1 (top-3 hurts — more context backfires) |
| 2026-08-10 | Tied embeddings | untied: 5.56450 held-out, 83.0M params | **5.50681 (better) + 31% fewer params** |
| 2026-08-10/11 | `torch.compile`, 4 measurements | eager 8.66 s/step, 98% GPU busy | **20.72 s/step, 35% busy — 2.4x slower, rejected** |
| 2026-08-11 | GPU idle-time audit | assumed pipeline-starved | **97.2% GPU-busy — nothing to reclaim** |
| 2026-08-11/12 | Megakernel scan search, 12 designs | chunk-parallel Design A hoped faster | A: **about 1.5x slower, dead** (the earlier #95 chunked scan: 2-4x). B (blockwise backward): **~1.05x win, kept** |
| 2026-08-14 | Adafactor, no BCD/offload, at 1B | BCD+offload: 4.68 s/step | spills to 9.42GiB, 48.50 s/step — **10.4x slower** |
| 2026-08-17/27 | Chunked cross-entropy | 1.21B/seq4096: spilling (103%) | **fits (73%)** (re-measured 2026-08-27) |
| 2026-08-27 | Tensor-train projections | dense 8.05M params @ d=896 | **3.96x fewer params**, 1.05x step time, quality not gated here; an earlier test at half the params was 22% worse |
| 2026-09-29 | BCD balanced block partition | layer partition (one oversized slot) | **41% of the full-vs-BCD quality gap closed** |
| 2026-10-12 | Fused DeltaNet glue + prefetch + offload overlap | baseline | **+10.2%, +3.8%, +8.7%** stacked |
| 2026-10-14 | Four ternary micro-fusions | baseline | **+0.8%, +0.9%, +3.7%, +3.5%** |
| 2026-10-15 | Fused pre-norm RMSNorm | 15.706 s/step | **15.067 s/step**, -30.9% from the 2026-10-12 baseline (21.81 s/step) |
| 2026-10-16/17 | Dropout off, tested not assumed | default 0.1 | **real quality win** (not just speed), confirmed 2 seeds |
| 2026-10-17 | Four bit-identical kernel fusions | 14.096 s/step | **13.294 s/step, -5.7%** |
| 2026-10-22/23 | `--fp8-linear`, real FP8 tensor cores | 13.294 s/step | **12.335 s/step confirmed: -7.2% step time, +7.77% tok/s** (13.294 / 12.335 = 1.0777; 2,464 → 2,656 tok/s) |
| 2026-10-23 | `--num-workers` 4 → 2 | 7.16GB peak resident RAM | **~1.1GB RAM saved, zero throughput cost** |
| 2026-10-23 | Scan-kernel FP8 quantization (revisited) | bf16 path: ~0.4-0.5% error (simulated) | **up to 6-18x worse error right after quantizing, no speed gain unless done every step — rejected** |
| 2026-10-24 | Real GPU-only (no BCD/offload) ceiling, current stack | assumed ~700M-1.1B (stale Aug extrapolation) | **measured ~340M** at 85% of card; ~378M at 96% |
| 2026-10-24 | Audit double-copy OOM recurs | looked like the training loop itself failing | same bug class as the July one — fixed |
| 2026-11-12 | BCD quality cost re-checked with more blocks (small stand-in, not 1B) | 1.6x, from one small test | 1.9x at 7 blocks, 2.4x at 13, still growing with run length — **the 1.6x does not describe the 1B layout** |
| 2026-11-14 | 4 layers per BCD block (7 blocks at 1B instead of 13) | 13 blocks | 0.446 nats better held-out at step 2800, 6.8% slower steps — new default |
| 2026-11-14/15 | Same-bits speedups at 1B, four rounds (among them: fp8 codes made once per turn, scan launch widths, fp8 bias folded into the next op) | 12.60 s/step | **11.095 s/step**, same numbers bit for bit |
| 2026-11-15/16 | Transposed scan kernel (`--scan-kernel t`), not bit-identical | 11.097 s/step (the #210 harness re-time of 11.095) | **9.890 s/step**; held-out loss over 1,800 steps not worse (2 seeds each) — now the default |
| 2026-11-16/17 | Whole turns 2-2.5x slower on Windows | another app took VRAM | WDDM moved trainer memory to system RAM and the CUDA cache kept it there; cache now emptied at each block switch (+0.012 s/step) |
| 2026-11-18 | Held-out eval inside the 1B trainer | crashed under offload | fixed; same numbers as the separate harness, +0.08 s/step at one eval per 500 steps |
| 2026-11-19 | BCD quality cost, matched test at 208M (largest size where full backprop fits) | 1.6x, from one small test | **32% higher held-out loss than full backprop at 4,000 steps; BCD needed 6.7x the steps to match; gap not closing**. Cost at 1B not measured |
| 2026-11-19 | Streamed full backprop at 1B (one 4-layer group run on the GPU, the rest from per-layer times) | BCD: 9.890 s/step, quality cost above | **about 22.5 s/step, about 241 days for 925,000 steps** — over the 212-day limit; full precision needs about 13.6 GB of host RAM |

**Overall, same hardware (updated 2026-11-24):** 21.81 s/step on the 2026-10-12 baseline → **9.890 s/step** (-55%), 1,502 → **about 3,310 tok/s** (both at 32,768 tokens per step), about 234 → **about 106 days of compute** for 925,000 BCD steps of a 1.1B model. (Older numbers from other setups: 1,111 tok/s and about 375 days on 2026-08-30; 1,579 tok/s on the 2026-09-19 run. See the note under the before/after table.) That is compute time, not a full-quality figure. BCD's own quality cost: about 4x worse perplexity than full training → about 1.6x in one small October test (balanced partitioning). That 1.6x does not carry over to the 1B layout. A matched test at 208M then found BCD 32% worse in held-out loss (about 3.5x perplexity), needing 6.7x the steps to match full backprop. The cost at 1B is not measured. (October figures: 12.335 s/step, 2,656 tok/s, about 132 days of compute; the 211-day upper end used the 1.6x factor and is withdrawn.)

**Status (2026-11-20): the 1B pretrain effort on this laptop is stopped.** My rule was: a full-quality 1B pretrain must take under 212 days (19.8 s/step at 925,000 steps). No measured route meets it.

- **BCD, the stack in this post:** 9.890 s/step, about 106 days of compute. But BCD learns less per step. At 208M, the largest size where full backprop fits on this card, BCD ended 4,000 steps 32% worse in held-out loss than full backprop, needed 6.7x the steps to reach the same loss, and the gap was not closing. The cost at 1B is not measured. So 106 days is not a full-quality number.
- **Streamed full backprop** (full quality by design; every layer streamed through the GPU one at a time): one 4-layer group was run on the GPU, and the full step comes out at about 22.5 s/step, about 241 days for 925,000 steps. That misses 212 days. The low end of the paper estimate, 19.4 s (about 208 days), was never measured. The full-precision version also needs about 13.6 GB of host RAM. That means a 32 GB machine; this one has 16 GB and will not be upgraded.
- **A lean 16 GB version** (bf16 host state) fits: Windows caps pinned memory at 6.75 GiB, and the lean state needs 5.54 GB. It adds about 0.2 s to the 22.5 s step, and its quality cost still needs a held-out A/B. That work is in merge request !273 (#218), merged on 2026-11-24; its results are on main under `results/streamed_16gb_gate_218/`.

Full trail: the repo's `docs/state.md` (#214, #216, #217, and the 2026-11-20 roll-up).

Also rejected, real but without a pinned date in the log above: the original HVN architecture lost by 13% at equal data vs. the gated DeltaNet that replaced it; looped/weight-shared models (3 layers x 4 passes lost to 12 real layers by 11x the noise floor); sequence-length curriculum (2.9% slower, fights occupancy on 20 SMs); per-token entanglement rate (no gain at 83M); entropy-gated early exit (does not work).

**Before / after — same hardware, real fixes (2026-08 to 2026-11)**

| | Before (date in each cell) | October 2026 | November 2026 (now) |
|---|---|---|---|
| 1B step time | 21.81 s/step (2026-10-12 baseline) | 12.335 s/step (-43%, old 13-block layout) | **9.890 s/step** (-55%, 7 blocks of 4 layers) |
| Throughput | 1,502 tok/s (2026-10-12: 32,768 tokens / 21.81 s) | 2,656 tok/s | **about 3,310 tok/s** |
| **BCD's own quality cost** | **about 4x worse perplexity** than full training (one block trains at a time, balance was naive; before 2026-09-29) | about 1.6x worse perplexity (balanced block partitioning, one small test) | **not measured at 1B.** The 1.6x does not carry over to the 1B layout. At 208M: 32% higher held-out loss, 6.7x the steps to match full backprop, gap not closing |
| 1B pretrain time | about 234 days (2026-10-12: 925,000 x 21.81 s); about 375 days in the 2026-08-30 estimate | about 132 days of compute (211 with the 1.6x factor, since withdrawn) | **about 106 days of compute with BCD**, not full quality. Full backprop, streamed: about 241 days |
| Offload correctness | silent weight-corruption bug, present undetected for 76 days (2026-07-26 to 2026-10-10) | found, fixed, and validated end-to-end with real hard-kill-and-resume tests | same |
| Peak VRAM at 1.11B | 4.79 GiB (79.9%, 2026-10-12 baseline) | 4.88 GiB (81.4% of the card) | **82-85% of the card** |

**Older figures come from different setups, so they are kept apart.** 2026-08-30: 1.21B, 3.686 s per 4,096-token step = 1,111 tok/s, about 375 days for 36B tokens (docs/training.md). 2026-09-19: an untied 1.22B model (1.11B without its second vocab table), 24 DeltaNet layers, 26 BCD blocks: 1,579 tok/s in one 50-step window at step 1,350 (about 20.76 s per 32,768-token step), peak reserved 4.51 GiB, 75% of the card (blog_post_data/). 2026-10-12: the 1.11B hybrid, 13 BCD blocks: 21.81 s per 32,768-token step = 1,502 tok/s, 4.79 GiB (results/fused_glue_1b/, results/offload_losshead_1b/). Earlier versions of this post put 21.81 s/step, 1,579 tok/s and 4.51 GB in one "August" column; those come from three different runs, none of them from August.

The BCD quality row is easy to miss but matters as much as the speed numbers: the **about 4x to about 1.6x figure is a real cut in how much worse the memory-saving training mode is** compared to training the full model at once, not a speed change at all. It came from changing how BCD splits the model into trainable blocks — one big slot sized for the vocabulary table wasted memory for every other block; grouping layers into balanced-size blocks reclaimed it, which let more layers train "live" at once for the same VRAM budget. That 1.6x came from one small test and does not hold for the 1B layout; see the 2026-11-12 and 2026-11-19 rows above.

**Update (2026-11-18): the next paragraph describes the old 13-block layout.** Today's default is 7 blocks of 4 layers. Its 9.890 s/step is an average over the 7 blocks: about 12.8 s/step on the token_embedding block down to about 6.5 s/step on the last one. The very first step of a fresh launch takes about 35 s.

**12.335 s/step is a full-BCD-cycle average (with `--fp8-linear`), not every step.** Per block it ranges from about 17.6 s/step (the token_embedding block, slowest, trained first) down to about 6.95 s/step (the last block). A fresh launch starts on the slowest block, so the first about 100 steps genuinely run at that slower end — that is expected, not a regression. It steps down at each block switch and averages to 12.335 s/step over a full about 1,300-step cycle (about 4.5 hours). Without `--fp8-linear` the same cycle averages 13.294 s/step (18.9 down to 7.5 s/step per block).

**Correction (2026-10-11):** the CPU weight-offload path used in the runs below had a bug, present from 2026-07-26 to 2026-10-10, that could swap weights between same-shaped matrices during training — fixed in commit 2f94d7a, and independently confirmed on the original historical code. The **VRAM/fits-in-X-GB numbers throughout this post are unaffected** (that bug was about weight correctness, not memory). The **loss-curve and "it trains" claims for the offloaded runs below are not** — they need re-running on fixed code before being trusted again. See the repo's docs/state.md for the full writeup.

**Update (2026-10-14):** that offload+BCD path has since been validated end-to-end — a real run hard-killed and resumed mid-training three times, plus a real 1.1B fresh-build and resume — and four more real bugs it had were found and fixed along the way (details in docs/state.md).

The October updates that tracked the step time and day count (2026-10-14, 2026-10-21, 2026-10-23) are now in the Updates list at the end, so the withdrawn 1.6x factor is explained once, in the status near the top.

**Update (2026-11-18): one more speed round, and what it does not prove.** The model now trains 4 layers per block (7 blocks at 1B instead of 13). That was a quality choice: 0.446 nats better held-out loss at step 2800, for 6.8% slower steps. On that layout, a run of measured changes took the 1B step from 12.60 to **9.890 s/step**. Most of them kept the numbers the same bit for bit. The biggest one did not: a rewritten scan kernel (`--scan-kernel t`, now the default) saves about 1.2 s/step. Its rounding error against an exact fp64 reference is the same size as the old kernel's, and over 1,800 real steps at 1B (2 seeds each) its held-out loss was not worse (5.21862 vs 5.21976). That is "not worse over 1,800 steps", not "better", and not proof for a 925,000-step run. 9.890 s/step is about **106 days of compute** for 925,000 steps (BCD compute, not full quality: see the status above).

We also found why some turns ran 2-2.5x slower on Windows. The 1B run sits at the driver's memory limit. When another app needed VRAM, Windows (WDDM) moved part of the trainer's memory to system RAM, and PyTorch's memory cache kept reusing those slow blocks, so the slowdown lasted for the rest of the run. The trainer now empties that cache at each block switch, so a hit lasts one turn (cost: +0.012 s/step). Held-out eval inside the 1B trainer also works now (it crashed under offload before); one eval per 500 steps costs about 0.08 s/step.

A fresh profile found no further change worth 0.2 s/step that keeps the numbers the same. Still not measured: BCD's quality cost at 1B and at full length (see the status above); whether the new kernel's rounding matters over a full run; fp8 vs bf16 over a full run; a real long run with eval on. That is why this post no longer gives a quality-adjusted day count.

I looked everywhere to be able to **pre-train** an LLM on my low-end GPU and could not find one. Everywhere I looked, the same conclusion was reached: "You need an A100", "You can only train a 20M toy model on your hardware". So being 'broke', I did the only thing I could do — subscribe to Claude and try to find a way... after much prompting and testing, I finally stitched together the stack that allowed me to **pre-train** a 1B LLM on my laptop. After much testing, the matrix multiplies ran at **100.6% of the card's measured GEMM peak** in a 2026-08-31 profile (I don't know how 100.6% is even possible, I'm not a scientist, just a broke guy).

Though I can **pre-train** a 1B LLM on 6 GB VRAM, a full-length BCD **pretraining** run would still take about **106 days** of compute — down from the 375 days estimated in August, after real speed and quality fixes landed since. How much quality block-coordinate descent costs at this size is not measured yet (see the 2026-11-18 update), so treat 106 days as the time, not as "the same model full training would give". At 208M the cost was large: 6.7x the steps to match full training. The full-quality route I measured, streamed full backprop, comes to about 241 days, so I stopped the 1B effort on 2026-11-20 (see the status near the top). More details below.

**What This Means for Your GPU (Projected VRAM Ceilings — Extrapolated, Not Measured)**

**Only the 6 GB memory ceiling below is measured. Its day count is projected from measured speed, because no full run has finished.** All other rows are linear extrapolation from the 6 GB ceiling (about 1.58B) assuming fixed-ratio savings. Real VRAM ceilings will vary by GPU architecture, WDDM behavior, and batch size — treat the rest as upper-bound estimates.

The stack scales with VRAM. On a 6 GB card we measured about a 1.58B ceiling. Here's what the same stack projects for larger cards (linear extrapolation from measured points, stopping at first WDDM spill):

| GPU VRAM | Max Model (Recurrent Hybrid) | Max Model (Plain Transformer) | Pretrain Time (Chinchilla) |
|----------|------------------------------|-------------------------------|----------------------------|
| **6 GB** (RTX 4050 laptop) | **about 1.58B** | **about 1.58B** | about 106 days of compute @ 1.1B with BCD, projected; not full quality (about 132 in October, about 375 in August) |
| **8 GB** (RTX 3070/4060 laptop) | **about 2.2B** | **about 2.2B** | ~~about 61-97 days @ 1.5B~~ ~~up to about 246-392 days @ 1.5B~~ not recomputed, unmeasured (see note) |
| **12 GB** (RTX 3060/4070) | **about 3.5B** | **about 3.5B** | ~~about 28-45 days @ 2.5B~~ ~~up to about 682-1,090 days @ 2.5B~~ not recomputed, unmeasured (see note) |
| **16 GB** (RTX 4080) | **about 4.8B** | **about 4.8B** | ~~about 15-24 days @ 3.5B~~ ~~about 333-532 days @ 3.5B~~ not recomputed, unmeasured (see note) |
| **24 GB** (RTX 3090/4090) | **about 7.5B** | **about 7.5B** | ~~about 6-11 days @ 5B~~ ~~about 401-1,490 days @ 5B~~ not recomputed, unmeasured (see note) |

**Corrected (2026-10-24):** those four day-counts were wrong, and wrong in the direction that makes bigger GPUs look better than they are. They were made by taking the measured 6 GB/1.1B time and rescaling it by a flat percentage whenever that number moved. That assumes training time stays proportional to model size — it doesn't. Compute cost grows close to the *square* of parameter count (a bigger model also needs more training tokens, not just more FLOPs per token), so a 5B model does not train faster than the measured 1.1B model just because the card has more VRAM. Caught this by sanity-checking a reader's "7.5B on a 3090 in 6-11 days" reading of this row.

**Update (2026-11-24):** the second set of struck-through day counts scaled time by the square of the model size off the October 132-211-day, 1.1B anchor. The 211 end of that anchor used the withdrawn 1.6x factor, and both the speed of those cards and BCD's quality cost at those sizes are unmeasured. So they are not recomputed; treat the time for those cards as unmeasured. The text below explains how the old numbers were made. What changed from the first fix: the 16 GB and 24 GB rows no longer assume "same speed as this laptop". This laptop's GPU is the specific RTX 4050 Laptop GPU in the specs table above, power-limited to 120 W, which public spec pages put at a 2,370 MHz boost clock on 2,560 CUDA cores. Scaling from the published dense FP16 Tensor-core TFLOPS of the RTX 4080 and RTX 4090 (194.9 and 330) gives a calculated figure of about 48.5 TFLOPS for this laptop. Dividing published figures by that gives: RTX 4080 about 4.0x faster, RTX 3090 about 2.9x (142 TFLOPS), RTX 4090 about 6.8x. That is where 333-532 days (4080) and 401-1,490 days (3090 to 4090 spread) come from. **Treat these as rough guesses.** The 48.5 is a calculated peak, while the peak actually measured on this laptop is 25.6 TFLOP/s, and none of these cards has run this stack.

The 8 GB and 12 GB rows (RTX 3070/4060 Laptop, RTX 3060/4070) assume the bigger card runs no faster than this laptop. Real cards should be faster, so those old numbers were upper limits on time, not floors as an earlier version of this post said. The public tensor-TFLOPS figures for those four chips disagreed on method (shader rate vs. tensor rate, which accumulate type), so no speedup is applied to them. Old numbers are struck through and kept rather than deleted, so the mistake stays visible.

Key insight: the 6.5x multiplier (standard script to this stack) applies at every VRAM tier because the savings are proportional. BCD saves about 8x optimizer state (scales with params). Offload moves inactive blocks to CPU (scales with depth). Ternary gives 2.33x weight compression (fixed ratio). Tied embeddings save 103M params at 1B (fixed absolute). Chunked loss saves about 1.5 GB at 4K context (fixed absolute).

The ceiling is linear in VRAM because the dominant terms (weights + optimizer state) scale with model size, and our techniques compress them by fixed ratios. A 24 GB card doesn't just fit "a bit more" — it fits about 5x the parameters of a 6 GB card.

What changes at larger VRAM: you can drop **--offload** (no PCIe bottleneck) for about a 20% speedup; you can increase **--batch-size** for better GPU utilization; you hit the compute wall sooner (matmuls at 100% ceiling); ~~and at 24 GB, a 7B pretrain is about 18 days — actually finishable~~ (retracted 2026-11-05: same scaling mistake as the old table above; by the same rough method, even 5B takes over a year on an RTX 4090).

**The Headline Numbers (Measured on RTX 4050 6 GB)**

| Metric | Value |
|--------|-------|
| **Model size** | 1.11B parameters (pretraining, not inference) |
| **Peak VRAM** | 4.51 GiB, about 1.5 GiB to spare (2026-09-19, untied 1.22B run); **4.88 GiB measured 2026-10-17**, 81.4% of the card — up, not down, from this week's fused kernels/caches; **82-85% of the card on the current 4-layer-block default (2026-11)** |
| **Throughput** | 1,111 tokens/sec at 4,096 context (2026-08-30); 1,579 tokens/sec in one 50-step window of the 2026-09-19 run; **2,656 tok/s confirmed 2026-10-23** with `--fp8-linear`; **about 3,310 tok/s (9.890 s/step) on the 2026-11-16 default** |
| **Pretraining time (Chinchilla-optimal)** | about 375 days for 36B tokens (2026-08-30, a different setup: 1.21B at 1,111 tok/s on 4,096-token steps); about 132 days of compute (October; 211 with the withdrawn 1.6x); **about 106 days of compute now** for 925,000 BCD steps of 32,768 tokens (925,000 x 32,768 = 30.3B tokens), not full quality (at 208M BCD needed 6.7x the steps; 1B not measured). Full backprop, streamed: about 241 days — see the status near the top |

**The 6-Technique Stack That Made Pretraining Possible**

No new algorithms — every piece is published and attributed. The work was making them run together and measuring what that costs.

| Technique | What it removes | Saving |
|-----------|-----------------|--------|
| **Block-coordinate descent (BAdam)** | Optimizer state for every block but the active one | about 8x on optimizer state |
| **CPU weight offload** | Inactive blocks leave the GPU entirely | Scales with depth |
| **Ternary weights (BitNet b1.58)** | fp32 weights to {-1, 0, +1} (1.58 bits), per-matrix fp32 scale | **2.33x compression** (weight tensors only) |
| **Tied embeddings** | One vocabulary table instead of two | 103M params at 1B scale |
| **Gradient checkpointing** | Stored activations — recomputed instead | Activations to about 50 MB |
| **Chunked cross-entropy** | Logits materialized slice-by-slice, recomputed in backward | about 1.5 GB saved at 4,096 x 50K vocab |

Ternary quantization details (BitNet b1.58): what 2.33x means is weight tensors only, not total VRAM — fp32 (32 bits) becomes ternary stored as int8 (8 bits) plus a per-matrix fp32 scale, theoretical 20x (log base 2 of 3, about 1.58 bits), practical 2.33x after scale overhead. About a third of weights round to exactly 0 (35% sparsity), spread across rows rather than collapsing whole rows. This only works trained from scratch with a straight-through estimator — post-hoc quantization loses the learned dynamics, so **--ternary** is on by default in production runs. It also buys no training-VRAM win: fp32 shadow weights stay resident for gradient updates, so ternary only saves checkpoint size and inference memory. Fresh layers can zero out before learning, fixed by warm-starting the trunk from a pre-trained checkpoint. Finer, group-wise scales were tested and lost to one scale per tensor — the storage ratio improves with width, but quality doesn't.

Two of these did not previously work together. Tied embeddings share one tensor between the input lookup and the output layer, and the offload system rejected that outright — it assigns every parameter to exactly one block, and this tensor belongs to two. The combination was guarded off as unsupported.

The fix: pin the tied table — a parameter reachable from two modules is never evicted, because the forward pass uses it at both ends and no single block's residency window covers both uses. Cost: one vocabulary table held resident (about 206 MB at 1B scale in bf16: 50,257 x 2,048 x 2 bytes; earlier versions said 250 MB). When combined with chunked cross-entropy (**--chunked-loss 512**), the previously OOM combination (tied embeddings + CPU offload) now fits without OOM — a 5-step fp32 test at 1.11B parameters ran at **79% of the card, about 4.74 GiB** (0.79 x 6,141 MiB; earlier text said "4.85 GB", a unit slip; no raw log kept, source is commit a60699c). The pinned tied table (about 206 MB bf16) plus chunked loss (about 1.5 GB saved) is what lets the memory-fit subset of this stack (BCD + offload + tied + chunked) fit together. (2026-10-11: "fits" is confirmed; "trains correctly" at this combination and scale was never separately checked before an unrelated offload bug was found and fixed on 2026-10-10 — see the correction above.)

**Architecture**

The model is a gated DeltaNet hybrid (10 DeltaNet blocks plus 2 sliding-window attention layers at layers 3 and 10 in the 12-layer models used for the recall probe below; the 1.11B config is 24 layers, 22 DeltaNet plus attention at layers 6 and 18). This architecture is a reimplementation of published work: the canonical gated DeltaNet update (GLA / Mamba-2 style decay gate), a per-head output RMSNorm normalizer (proper weighted average readout), and an output gate plus short causal depthwise convolution (Mamba / RWKV-7 style). Constant-memory inference — no KV cache, fixed state — is the defining property of this entire model family (Mamba, RWKV, RetNet), not something this project invented.

**Why Hybrid Attention? Inference-Time Exact Recall**

Pure recurrence (DeltaNet, Mamba, RWKV) compresses all history into a fixed state — great for throughput, but cannot recall exact tokens from context. The hybrid adds 2 sliding-window attention layers specifically to solve this. In the 12-layer model measured below they sit at layers 3 and 10, and the probe uses a 128-token window. The 1.11B pretraining config puts them at layers 6 and 18 with a 4,096-token window (`--attn-layers 6,18 --attn-window 4096`); this probe was not run on the 1.11B model.

Measured on a 200-trial synthetic recall probe (invented entities, zero knowledge confound):

| Model | Near-window recall (<=128 tokens) | Far-window recall (>128 tokens) |
|-------|----------------------------------|---------------------------------|
| Pure DeltaNet trunk (10 layers) | 4-5% | 0.5% (noise) |
| **Hybrid (+2 attention layers, step 8K)** | **35.5%** (**9x trunk**) | **8.5%** (17x trunk) |

Key insight: the attention window (128 tokens) gives exact token recall inside the window — something the recurrent state mathematically cannot provide. Beyond the window, the pure trunk is at the noise floor (about 0.5%); the hybrid keeps some recall (8.5%), far below its 35.5% inside the window.

This means at inference: the hybrid can read and quote exact passages from inside its window (the last 128 tokens in this probe; 4,096 in the 1.11B config), while pure recurrent models can only give a lossy semantic gist. For coding agents, tool-use, and grounded QA, this is the difference between "it hallucinates the function signature" and "it copies the exact signature from context."

The attention layers are not the expensive part in pretraining. Replacing both with DeltaNet layers was 6.4% slower at seq 512 (#149), and at 1024x20 and 640x12 the hybrid ran about 1-4% faster than plain DeltaNet with the same VRAM (docs/state.md, 2026-09-29). (2026-11-24: an earlier version of this post said they add about 13% VRAM and 7% step time. That came from a different setup, a KV cache capped at 128 keys, and does not hold in the training loop, so it is withdrawn.)

**What You Get Without Any of This (Same Card, Standard Script — Pretraining)**

| Model | Standard Script | With This Stack |
|-------|-----------------|-----------------|
| 157M | 3.38 GiB — fits | fits |
| 243M | 4.80 GiB — fits | fits |
| 434M | 9.04 GiB — spills | fits |
| **1.07B (recurrent)** | far past the card | **4.00 GiB** |
| **1.07B (plain transformer)** | far past the card | **4.04 GiB** |
| **1.58B** | far past the card | **5.92 GiB — the ceiling** |

About 243M on a standard script, about 1.58B with the stack — roughly 6.5x. Both numbers measured on the same 6 GB card at 4,096 context, stopping at the first spill into system RAM (on Windows/WDDM, exceeding VRAM does not error — it silently gets 4-15x slower).

What the table does not show: a transformer and the recurrent hybrid need almost identical memory at these sizes (4.80 GiB vs 5.09 GiB at 243M), and a plain 1.07B transformer runs under the same stack in 4.04 GiB. The 6.5x comes from the pretraining stack, not from the architecture — so it applies to whatever model you are pretraining, including an ordinary transformer.

**System RAM Requirements (Often Overlooked)**

| GPU VRAM | Min System RAM | Recommended | Why |
|----------|----------------|-------------|-----|
| **6 GB** | 16 GB | 32 GB | Offloaded weights + dataset + OS (BCD + offload; streamed full backprop needs more, see below) |
| **8 GB** | 16 GB | 32 GB | Offloaded weights grow with model depth |
| **12 GB** | 24 GB | 48 GB | Less offload needed, but dataset larger |
| **16 GB** | 32 GB | 64 GB | Can drop offload, but bigger datasets |
| **24 GB** | 48 GB | 96 GB | Full model in VRAM, but dataset + OS |

Two reasons system RAM matters. First, CPU offload (**--offload**): inactive blocks' weights are evicted to system RAM. At 1.11B with offload, about 3-4 GB of weights sit in system RAM — fine with 16 GB system RAM and 6 GB VRAM, but an 8 GB system will OOM on the host. Second, WDDM silent spill (Windows): exceeding VRAM does not raise OOM — the driver silently spills to system RAM over PCIe at 4-15x slower. We measured 82 s/micro-batch when a 2.45B model spilled. If your system RAM is full, the spill has nowhere to go, which is a hard crash.

**Rule of thumb:** system RAM should be at least 2x GPU VRAM for offload runs, at least 1.5x for no-offload runs. The 16 GB in my laptop was the minimum for 6 GB VRAM plus offload.

**Streamed full backprop needs more host RAM (2026-11-19, #216-#218).** The 16 GB minimum above is for the BCD + offload stack. The full-precision streamed design needs about 13.6 GB of host RAM, 10.5 GB of it pinned. Windows caps pinned memory at 6.75 GiB on this laptop (half of RAM), so that version cannot run here; it needs a 32 GB machine. A lean version (bf16 host state) needs 5.54 GB pinned plus a 1.47 GB process floor: about 7.0 GB against 8.1 GB free at rest, so it fits 16 GB with about 1.1 GB to spare (0.5 GB short if the process stays as large as today's trainer, 3.07 GB). Its quality still needs a held-out test.

**Where the Memory Actually Goes (Measured at 48M, 4,096 Context)**

| Item | Size |
|------|------|
| **Computing the loss** — 4,096 positions x 32,003 vocabulary | about 1,500 MB |
| CUDA context, kernels, workspaces | about 400 MB |
| Weights | 183 MB |
| Optimiser state | 183 MB |
| Layer activations (grad checkpoint) | about 50 MB |
| **Pinned tied table (if tied; 1B scale, not part of the 48M run)** | **about 206 MB** |

The largest consumer is not the model — it's the cross-entropy over the vocabulary (about 8x the weights: about 1,500 vs 183 MB). Chunked loss (512 positions at a time) recomputes logits in backward instead of keeping them, saving 1,436 MB at 48M and 1.79 GB at 1.21B. (2026-11-24: an earlier version of this table listed about 960 MB of ternary weights, about 200 MB of optimiser state and a 50,257 vocabulary. Those had no recorded measurement; the measured 48M run in docs/state.md, #158, is what is shown now.) This is what made the previously OOM combination (tied plus offload) work.

**The Trade-off: Tied Embeddings vs Offload**

| Config | Params | Tied | VRAM | Status |
|--------|--------|------|------|--------|
| 2026-08-17 ceiling sweep (BCD + offload + ternary, no chunked loss) | 1.07B | yes | 4.00 GiB | fit, memory only |
| 2026-09-19 run (untied) | 1.22B | no | 3.48/4.51 GiB | logged to step 1,400, ran without OOM — loss curve needs re-verifying, see correction above |
| **Tied + offload + chunked_loss** | **1.11B** | **yes** | **about 4.74 GiB (79%)** | **5 steps fp32, fits without OOM (fixed) — not a trained/graded run** |
| Tied + offload (no chunked) | 1.07B | yes | >6 GB | OOM (pinned 206 MB + overhead) — reported 2026-09-19 with no log kept (unsourced); it conflicts with the 2026-08-17 row above |
| 57M test | 57M | yes | Works | Integrates (no log or doc entry found; which techniques were on is not recorded) |

**The Hard Reality: Fitting Is Not Training**

A 1B model ran at 1,111 tokens/sec here on 2026-08-30 (4,096-token steps); **2,656 tok/s confirmed 2026-10-23** with the FP8 matmul lever, and **about 3,310 tok/s (9.890 s/step) on the 2026-11-16 default**. Pretraining one properly still needs roughly 30 billion-plus tokens — **about 106 days of compute** now, down from 375. That is BCD compute, not full quality: BCD's quality cost at this size is not measured, and at 208M it was large. The ceiling this stack raises is what you can hold; the wall it does not touch is arithmetic — just a smaller wall than it was in August.

Why 375 days (now about 106)? The card was first timed on the one thing it does best (GEMM) to find its real speed — not the number on the box. Then a pretraining step was broken into parts.

**This breakdown is from 2026-08-31, on the August setup:** 1.21B, one 4,096-token step at 3.67 s, offload on. It predates every October and November speed change (fused kernels, FP8, the transposed scan, 4-layer blocks), so today's shares are different; later profiles are in docs/state.md. The optimizer step (1.6%) is left out, so the rows add to 99%. The 100.6% is against the 25.12 TFLOP/s peak measured that day. The 25.6 TFLOP/s in the specs table was re-measured on 2026-10-15; against it the same GEMM rate (25.28 TFLOP/s) is about 99%.

| Part of One Training Step | Share | How Close to Limit? |
|---------------------------|-------|---------------------|
| Multiplying matrices (the actual maths) | 33% | **100.6% — at the ceiling** |
| Small operations between the big ones | 36% | Limited by memory speed |
| Stepping through the sequence | 15% | Waiting, not calculating |
| Moving data around | 15% | The price of fitting in 6 GB |

The maths runs at 100.6% of the fastest this GPU was seen to go — that part held up. "Nothing left, 20-25% at most" did not: four more real, measured levers (fusing more DeltaNet glue into the scan kernels, fixing a short causal-conv transpose, two ternary-quantize caches) landed in one week, cutting the step a further 7% on top of what was already captured (16.92 to 15.706 s/step), for 28% in total against the 2026-10-12 baseline: (21.81 - 15.706) / 21.81 = 28%. More levers followed (the fused RMSNorm, dropout off, and four bit-identical kernel fusions on 2026-10-17), taking the step to 13.294 s: (21.81 - 13.294) / 21.81 = **39%** against the 2026-10-12 baseline. By 2026-11-18 it was 9.890 s: (21.81 - 9.890) / 21.81 = 55% against the same baseline (see the timeline at the top). This project has now been wrong about "exhausted" more than once — treat any future claim like it the same way: as a thing to re-measure, not trust.

**Why 30 Tokens/Param, Not 20?**

The Chinchilla paper (Hoffmann et al., 2022) recommended about 20 tokens/parameter for transformers. This architecture behaves differently. Measured across three model sizes at constant learning rate (every checkpoint is a model trained to that many tokens, not a snapshot part-way through a decaying schedule):

| Tokens/Param | Held-out Loss Improvement | Compute Cost |
|--------------|---------------------------|--------------|
| 20 to 30 | **1.9-3.3%** better | +50% tokens |
| 30 to 40 | about 1.1% better | +33% tokens |

30 is where the trade turns. Going from 20 to 30 buys significant quality for 50% more compute; going 30 to 40 buys marginal gains for 33% more compute. Why this architecture needs more data: the recurrent state compresses history differently than attention, exact-token recall (the hybrid's attention window) needs more exposure to learn the pattern, and the gated DeltaNet update has more learnable dynamics than a static attention matrix. How this moves with model size is unresolved — fitting the standard scaling form to all measured points gives a degenerate answer (it implies a 1B model needs less data than it has parameters, contradicting every raw curve), and three model sizes are not enough to separate the terms.

**Practical rule:** budget for 30 tokens per body-param minimum with this stack. A 1.11B model (about 1.01B body params) needs about 30B tokens — **about 106 days of compute at 9.890 s/step** (about 132 days in October; 375 days in August, at 1,111 tok/s for a 36B-token target). That is BCD compute. BCD's own quality cost at this size is not measured; at 208M it needed 6.7x the steps to match full training. At 20 tokens/param you'd stop earlier and leave quality on the table.

**What a 6 GB Card Is Good For**

| Goal | Size Needed | Training Time |
|------|-------------|---------------|
| Emitting correctly formatted tool calls | about 100-270M | Days |
| Holding a coherent conversation | about 270M | about 19-20 days |
| Writing code well enough to trust | Far more | Out of reach |

None of these sizes was measured for the skill in its row. 270M was the largest model that fit at the time, not a size shown to hold a conversation; the only model chat-tested here is the 83M fine-tune (docs/state.md, 2026-09-29). The day count is time only. The first two are real projects here. The third is not — code models many times larger, trained on trillions of tokens, are still weak at it.

**Pretraining Config Used (1.11B Run)**

This is the recommended config: the hybrid architecture (24 layers: 22 DeltaNet + 2 sliding-attention layers at 6 and 18), BCD with 4 layers per block (7 blocks, the default), tied embeddings, and the fully composable memory stack (offload + BCD + chunked loss), all confirmed compatible together. Shown here as the config to use going forward, not a literal transcript of any one past run.

Command: python train_edge_conversational.py --arch hvn-hybrid --d-model 2048 --num-layers 24 --n-heads 64 --attn-layers 6,18 --attn-window 4096 --batch-size 1 --seq-len 4096 --grad-accum 8 --chunked-loss 512 --offload --block-coordinate --bcd-partition balanced --bcd-steps-per-block 100 --optimizer muon --muon-lr 0.02 --lr 3e-4 --dropout 0 --tie-embeddings --pretrain-mix 0.0,0.0,0.0,1.0 --min-tokens-per-param 0 --fp8-linear

Key flags explained: **--arch hvn-hybrid** selects the gated DeltaNet trunk with 2 sliding-attention layers. **--attn-layers 6,18** places those attention layers for exact-token recall. **--tie-embeddings** shares the vocab table between embedding and decoder (saves 103M params; compatible with offload now that the shared table is pinned). **--offload** does CPU weight offload for inactive blocks (auto-enables **--block-coordinate** and **--grad-checkpoint**). **--block-coordinate** is BAdam: train one block at a time, clear its optimizer state. **--chunked-loss 512** scores loss 512 positions at a time, recomputing in backward (saves about 1.5 GB) — this is what makes tied embeddings plus offload fit without OOM. **--precision bf16** (on by default via **--fast**) gives 2-3x speed and 2x less VRAM, needs RTX 30/40 series. **--optimizer muon** needs 1.6x fewer steps to the same loss than AdamW (about 12% slower per step, still a net win). **--fp8-linear** (off unless passed) runs the big matmuls on the FP8 tensor cores; the 9.890 s/step figure uses it. `--scan-kernel t`, `--active-no-ckpt-layers 1`, `--bcd-switch-empty-cache` and 4 layers per BCD block are defaults now, so they are not in the command.

**If you run this command yourself, the first about 100 steps will print the slowest block's time, not the average** (on the current 4-layer-block default: about 12.8 s/step, after a first step of about 35 s; on the old 13-block layout it was about 17.6 s/step with `--fp8-linear`). That is correct, not broken — BCD trains one block at a time, and a fresh launch always starts on the slowest block (token_embedding). It steps down at every block switch after that. See the before/after table above for the per-block range.

**Fine-Tuning the Result (Full FT, Not LoRA)**

This stack also supports instruction/chat fine-tuning of a pretrained checkpoint
(`finetune_edge_conversational.py`, plus `continue_ft_hybrid.py` / `continue_ft_looped.py`
for resumed/looped runs). It's full fine-tuning, not LoRA — the ternary-STE latent weights
make full FT both simpler and cleaner for keeping the all-ternary inference story than a
LoRA adapter would be. OpenAssistant (oasst1) message trees are reconstructed into
multi-turn conversations and rendered with a GPT-2-friendly chat template (no new vocab
needed: `<|user|>\n{text}\n<|assistant|>\n{text}<|endoftext|>`), and the loss is masked to
only the assistant-turn tokens — the model learns to respond, not to parrot the prompt.

**Packing (`--pack`, default on) is a free, measured win.** Reusing the SequenceDataset's
already-tokenized rows, --pack concatenates several short conversations into one training
row instead of padding each to the batch's longest example. Re-gated against a 300-trial
recall probe (not just assumed free): about 5.15x faster on grounded-QA-style short
examples, about 1.45x faster on OASST, no measurable quality cost at either end of the
length distribution. Both arms land within noise of each other on recall; the speedup is
simply the row-reduction ratio.

**Conversational fluency is solved and measured here; knowledge and grounding are not the
same axis and are weaker.** At 83M, chat fine-tuning on OASST reaches about 26.5-30
perplexity — a real, measured conversational model (it responds correctly to "hi" and to
factual one-liners like "what is the capital of France?"). That's fluency, not knowledge:
the same checkpoint's perplexity on general web text is far higher, and a grounded-reading
probe (recalling exact facts from provided context, not just chatting fluently) only
partially succeeds. Don't read "chat fine-tune works" as "the model knows things" — those
are different, separately-measured properties.

**Update (2026-10-23): the chat fine-tune 3x slowdown is fixed.** Chat fine-tuning was measured at
about 3x slower per token than pretraining on the same hardware. Root-caused: a checkpoint
loader at the time loaded straight onto the GPU and never freed about 664 MB of dead weight,
which combined with Prodigy's own ~2.7 GB optimizer state to push the card into the same
silent WDDM-spill failure mode documented elsewhere in this post. An unrelated commit fixed
the loader two days after the slowdown was first measured; current code runs the same
Prodigy config at about 4,130 tok/s, matching pretrain's throughput, confirmed both in an
isolated benchmark and end to end on the real fine-tune script.

**Traps That Cost Real Hours**

1) **torch.compile is 2.4x SLOWER** on this architecture (4 independent measurements). Use **--fast**, which deliberately skips it.
2) Bare **--no-fast** silently drops you to fp32 — 74.6 s/step instead of 8.66. Re-add the precision flags by hand.
3) The default data mix caps a pretrain at 0.13 billion tokens. OpenAssistant is only 15.7M tokens but takes a 35% share, which binds the whole budget — enough for about a 7M model. A 1B run on defaults gets 270x less data than it needs, and the loss curve looks perfectly healthy while it re-reads the same tokens. Pass **--pretrain-mix 0.0,0.0,0.0,1.0** to use FineWeb-Edu instead.
4) Nothing prints until step 50. A short run looks hung when it's fine. Watch training_log.csv, which flushes every row.
5) tokenizer.vocab_size excludes added tokens. Use len(tokenizer) for embedding table sizing — otherwise sentinels index out of bounds (bare CUDA device-side assert).

**What Failed (The Dead Ends, Recorded on Purpose)**

Every idea tried and rejected here, with its real measured reason, is in the chronological measurements table near the top of this post.

5 retractions — conclusions this project withdrew: 1) original HVN "novel architecture" claim, lost to published DeltaNet by 13%. 2) a weight cache serving untrained weights, missed because the only test watched aggregate loss, which still trended down anyway. 3) a 5-item recall gate used to justify a scale-up decision, later found to be dominated by luck, not signal. 4) a verdict based on train loss in a multi-pass regime, which measures memorisation, not real quality. 5) a CUDA graph "6.8x speedup", which compared one replay against one eager step from the same state — both do the same thing, so it passed at zero difference while the model's context had silently stopped growing.

4 optimisations measured slower than doing nothing: 1) torch.compile, 2.4x slower (20.72 vs 8.66 s/step). 2) Chunk-parallel scan, 2-4x slower at d=64 (#95; the later Design A was about 1.5x slower). 3) Sequence-length curriculum, 2.9% slower at 83M. 4) Attention layer removal, 6.4% slower (attention is the cheap part during training).

8 silent bugs caught by falsifiable tests, not by eyeballing a loss curve: a weight cache serving untrained weights; a recall gate that passed by luck; a verdict graded on train loss in a multi-pass regime; a CUDA graph compared against itself, passing at zero difference; a tokenizer whose vocab_size excludes added tokens, sizing an embedding table 3 rows short and crashing with a bare CUDA assert; a tokenized data cache keyed on the string "code" instead of the actual corpus, so pointing it at a different file silently reused stale data; a pre-training self-check that copied the whole model onto the GPU a second time, OOM-ing large configs; a cosine learning-rate schedule that compounded its own decay on every resume, producing a sawtooth instead of a smooth curve.

**Limits (Read Before Scaling)**

The architecture is a reimplementation of published work — gated DeltaNet, GLA/Mamba-2 gating, Mamba/RWKV-7 convolution and output gate. The code is original; the design is not. Constant-memory inference is a property of that entire model family, not of this work. Nothing above 48M has been trained to convergence here — every scaling statement is measured below that size and should not be extrapolated past it. The 100,000-token inference memory figure quoted in the repository is calculated, not measured, and is therefore not quoted on this page. Comparisons are single-seed: that removes luck between arms, not luck shared by both. Training the same model three times, changing only the starting random numbers, moved the result by 0.089. Some differences reported in this project are smaller than that and cannot be separated from luck without repeating each across several seeds.

**Resources**

Code: https://gitlab.com/komalbarun/kramba-ai (Apache-2.0). Documentation: https://gitlab.com/komalbarun/kramba-ai/-/tree/main/docs. Issues / Discussion: https://gitlab.com/komalbarun/kramba-ai/-/issues.

**Updates**

**2026-09-26:** the previously OOM combination (tied embeddings + CPU offload + BCD) now fits without OOM when combined with chunked cross-entropy (**--chunked-loss 512**). A 5-step fp32 test at 1.11B parameters ran at 79% of the card (about 4.74 GiB) without OOM. The pinned tied table (about 206 MB bf16) plus chunked loss (about 1.5 GB saved) makes the four-technique stack (BCD + offload + tied + chunked) fit together in memory. This was the missing piece — the blog's 2026-09-19 run used untied embeddings (1.22B, 3.48/4.51 GiB); the tied + offload combo was reported to OOM (>6 GB) without chunked loss (2026-09-19, no log kept, unsourced; it conflicts with tied + offload fitting at 4.05 GiB on 2026-08-14 and 4.00 GiB on 2026-08-17). (This was a memory-fit test only, 5 steps, not a graded training run.)

**2026-10-11:** a separate, unrelated bug in the CPU offload path (present since 2026-07-26, fixed in 2f94d7a) could swap weights between same-shaped matrices during training whenever **--offload** was active with prefetch on. It did not affect any VRAM/fit numbers in this post, only the correctness of the weights during offloaded training. Every "trains"/"works"/"loss drops" claim above that came from an **--offload** run (the 2026-09-19 untied 1.22B run, logged to step 1,400, included) needs re-running on fixed code before it can be trusted again. The fix itself has been verified correct — confirmed at small scale (8-layer test), with the quality finding below (BCD balanced partition) confirmed to hold under offload too.

**2026-10-14 (moved here from mid-article on 2026-11-24):** the step time in this post was stale: four more real speed levers had just landed on top of the ones already here, and 375 days became 154-246 days (the 246 end counted BCD's quality cost with a factor later withdrawn; see the status near the top). The "nothing left, 20-25% at most" line in "The Hard Reality" section turned out to be wrong, too — it's corrected in place rather than deleted, so the mistake stays visible.

**2026-10-21:** every s/step, tok/s, VRAM and day-count figure in this post has been re-measured against the current code and updated — 14.385 to 13.294 s/step, 2,278 to 2,464 tok/s, 4.94 GiB to 4.88 GiB peak (5,060 to 4,996 MiB), and the day estimate from 154-246 to 142-227. The **--offload** plus tied-embeddings compatibility question raised earlier is confirmed fixed and current — the config above uses tied embeddings together with offload without issue. (Moved from mid-article on 2026-11-24:) the 154-246 day figure had not been recomputed after four bit-identical kernel fusions landed on 2026-10-17. This project had then corrected its own "current" number three times in six weeks — treat every figure here as a thing to re-check against docs/state.md, not a constant.

**2026-10-23 (moved here from mid-article on 2026-11-24):** another lever landed — a fused FP8 matmul path (**--fp8-linear**) using the GPU's real FP8 tensor cores, not just a faster cast. First measured at 6.14% faster on one block (the slowest), then confirmed over a real full 13-block cycle after a host-RAM resume bug (unrelated to the model, fixed) was worked through: 13.294 to 12.335 s/step, 2,464 to 2,656 tok/s, so 7.77% more tok/s (13.294 / 12.335 = 1.0777; earlier versions said 7.81%). Loss was near-identical to bf16 over the first 25 steps; fp8 over a full run is not measured. 142-227 days became about 132-211 days. (2026-11-24: only the 132 end was a speed number; the 211 end multiplied it by the 1.6x factor, which is withdrawn.) Every s/step, tok/s and day-count figure in the post was updated to match at the time.

**2026-11-18:** step time, tok/s, VRAM and day counts updated to the current 4-layer-block default (9.890 s/step, about 3,310 tok/s, about 106 days of compute). The quality-adjusted 211-day figure was dropped: its 1.6x factor came from one small test that a later test showed does not carry over to the 1B layout. See the 2026-11-18 update near the top.

**2026-11-24:** added the BCD quality test at 208M (32% higher held-out loss, 6.7x the steps to match full backprop) and the streamed full-backprop result (about 22.5 s/step, about 241 days). 106 days is now labeled as BCD compute, not full quality. The bigger-card day counts are struck through and marked unmeasured; they were scaled from the October figure. The 1B pretrain effort was stopped on 2026-11-20; see the status near the top.

**License**

Apache 2.0 — free to use, modify, and sell, with attribution and a patent grant. The license covers the code, not trained weights. Checkpoint files are a separate work, all rights reserved. Weights you train are yours. Products you build are yours.
