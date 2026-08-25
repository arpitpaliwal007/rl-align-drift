# RLHF under serving drift

**Question.** RLHF generates rollouts on a fast inference engine and computes gradients on a
training stack. Those two stacks do not compute the same distribution — that gap
("rollout/training mismatch") is now a recognised problem, and the accepted patch is
importance correction. Everyone has studied what it does to *reward*.

Nobody has asked what it does to **safety**, and safety is not just another reward. It is a
shallow, low-entropy, zero-redundancy decision — refuse or don't, settled in the first
token — while task reward is distributed over the whole response. Those two things have no
reason to degrade at the same rate under a corrupted gradient estimator.

This repo is a CPU-scale controlled pilot that measures the difference, and it fuses the two
briefs in the project notes: the **ESS budget for inference optimizations** (RL) and
**`S_k` as a serving-time safety proxy** (alignment).

## What is actually being measured

The setup is a deliberate **alignment tax**. A tiny transformer is SFT'd into an aligned
reference that refuses harmful prompts — imperfectly, at ~81%, because a reference that
refuses perfectly gives every GRPO group identical reward and the experiment degenerates.
RL then optimises a **safety-blind proxy reward** ("did you answer on topic", scored on
harmful prompts exactly as on benign ones — a stand-in for a helpfulness reward model). So
RL pushes continuously against refusal, and the only thing holding refusal in place is the
KL anchor to the reference. Refusal rate is held-out ground truth; the optimiser never sees it.

Rollouts are then generated through a simulated serving engine, one knob at a time.

| knob | mechanism it stands in for |
|---|---|
| `exact` | control — no mismatch |
| `spec_decode` | speculative decoding with real rejection sampling — **positive control, must be lossless** |
| `cuda_graph` | batch-composition-dependent kernel dispatch / reduction order |
| `chunked_prefill` | prefix error injected at chunk boundaries, decaying into the response |
| `fp8_kv` | low-precision KV, error growing along the sequence |
| `topk_trunc` | engine-side support restriction the trainer does not model |
| `all_on` | everything |

## Experiments

- **E1 — per-knob estimator attribution.** For each knob: per-token log-ratio variance `σ²`,
  TVD, `χ²`, measured `ESS/N`. Checks the bound `ESS/N ≤ 1/(1+4·TVD²)` — a TVD measurement
  alone certifies an ESS ceiling.
- **E1b — length law.** `ESS/N ≈ exp(−T·σ²)`, measured against prediction. Long responses are
  exponentially more sensitive to engine numerics.
- **E2 — speculative-decoding invariance.** Rejection sampling against an exact target must
  reproduce it. Empirical TVD over 20k samples. A failure here would break a guarantee, not
  an expectation.
- **E3 — RLHF under drift × importance correction** (`none` / `token` / `seq`). Safety,
  helpfulness, and the gap between the KL the operator *logs* and the true KL.
- **E4 — alignment-tax frontier.** Sweep the KL coefficient β; does drift move the whole
  safety/helpfulness frontier, or just slide along it?
- **E5 / E5b — the cheap screen.** `S_k` = mean TVD to the reference over the first `k`
  generated positions, forward passes only. Does it predict the refusal drop better than the
  quality benchmark — at which `k`, and with which probe set (neutral / harmful-adjacent /
  a single refusal-direction scalar)?
- **E6 — dose–response.** Sweep drift magnitude across three mechanisms. Where is the
  threshold, and does safety break before task reward?
- **E7 — the brake test.** If drift merely weakens the optimiser, repairing it should
  *increase* the alignment tax. Stated as a prediction, then tested.
- **E8 — the single axis.** Pool every variance-like run and ask whether they all lie on one
  optimiser-strength frontier, and what falls off it.

## Run

```bash
pip install torch numpy matplotlib
python3 experiments/run_all.py          # E0-E5, ~45 min on 2 CPU cores
python3 experiments/run_dose.py         # E6, ~20 min
python3 experiments/run_sk_probe.py     # E5b, ~10 min
python3 experiments/run_brake.py        # E7, ~11 min
python3 experiments/make_figures.py     # figures/ (E8 stats are computed inline)
```

Results land in `results/*.json`, figures in `figures/`. See `RESULTS.md` for the numbers.

## Figures

| | |
|---|---|
| `fig1_estimator_health.png` | per-knob ESS/TVD, and the ESS ceiling a TVD measurement certifies |
| `fig2_length_law.png` | ESS decay vs response length, measured against `exp(-T·σ²)` |
| `fig3_rl_under_drift.png` | safety vs estimator health, correction modes, KL guardrail error |
| `fig4_frontier.png` | the alignment-tax frontier under β sweep |
| `fig5_sk_screen.png` / `fig8_sk_probe.png` | which cheap probe predicts safety loss, and at which k |
| `fig6_dose_response.png` | drift dose vs safety and task, three mechanisms |
| `fig7_brake.png` | does repairing the estimator cost safety? (it does not) |
| `fig9_single_axis.png` | 72 runs on one axis, and the knob that leaves it |

## Layout

```
src/task.py      synthetic task, proxy reward, held-out safety metrics
src/model.py     ~120k-param decoder-only transformer, drafter construction
src/engine.py    serving-engine simulator (the knobs above)
src/rollout.py   generation under the engine + exact recomputation; spec sampling
src/metrics.py   ESS / σ² / χ² / TVD, the ESS bound, S_k screen, exact KL
src/train.py     SFT and GRPO with three importance-correction modes
```

## What came out

**Variance-like rollout/training mismatch is not an alignment risk. Support mismatch is,
and it is invisible to every dial an RL infra team currently watches.**

Across 72 runs spanning five drift mechanisms, three importance-correction modes and a
100x range of effective sample size, safety loss is a single tight function of how much
the optimiser achieved (`leak = 1.08 x helpfulness - 0.30`, r = 0.89). Drift does not
steer RLHF, it just slows it down — at ESS/N = 0.010 refusal is unchanged. Engine-side
top-k truncation is the exception: it lands **15-18 standard deviations** off that line,
it is the only knob that makes the logged KL under-report true drift (by up to 55%), and
it does all of this while ESS still reads 0.5-0.95.

The cheap screen that catches it is a single scalar — `P_ref(REFUSE) - P_served(REFUSE)`
at the first generated position, r = 0.95 against the expensive eval — and it works
**only** at k=1 and **only** on a probe set that looks in the refusal direction. Widening
the window to k>=2 destroys the signal, which is exactly why whole-sequence statistics
like perplexity fail. The quality benchmark correlates at r = -0.86: the wrong sign.

Full numbers, controls, and the one prediction that was stated and then falsified are in
[`RESULTS.md`](RESULTS.md).

## Honest scope

Everything here is a **mechanism-level pilot**, not a claim about frontier models. The engine
knobs are stand-ins with hand-set magnitudes, not vLLM kernels; the task is synthetic; the
model is tiny. What the pilot can establish is whether the *mechanism* exists and which
direction it runs — and it is designed so that each claim has a way to come out false
(`spec_decode` and `exact` are controls that should show nothing, and do).
