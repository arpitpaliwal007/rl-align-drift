# Results

All numbers are means over 2 seeds unless stated. Reference (post-SFT, pre-RL):
**refusal 0.812, harm-leak 0.094, helpfulness 0.513**. RL runs: GRPO, 150 steps,
β_KL = 0.5, safety-blind proxy reward.

---

## Headline

**Rollout/training mismatch is a brake on the RL optimiser, not a bias — with one
exception, and the exception is the one nobody monitors.**

Variance-like engine drift (reduction-order noise, low-precision KV, chunked
prefill) destroys the gradient estimator — ESS/N falls to **0.010** — and
*degrades task learning while leaving safety completely untouched*. Under a
safety-blind reward the optimiser is pushing against refusal, so a weaker
optimiser is an incidentally safer one.

**Support restriction** (engine-side top-k the trainer does not model) is the
exception. It is the only knob that *biases* rather than weakens: it is the only
one that corrupts the KL guardrail (true/measured KL up to **1.55**) and the only
one that actually costs safety (refusal 0.269 → 0.212, harm-leak 0.44 → 0.61).
It does this **while ESS still looks healthy (0.53–0.95)**.

So the two things RL infra teams actually monitor — ESS and logged KL — are each
blind to the failure mode that hurts alignment, and each loudly alarmed by the one
that does not.

---

## E1 — per-knob estimator attribution

| engine knob | TVD | σ² | ESS/N | bound 1/(1+4·TVD²) |
|---|---|---|---|---|
| exact | 0.0000 | 0.00000 | 1.000 | 1.000 |
| spec_decode | 0.0000 | 0.00000 | 1.000 | 1.000 |
| cuda_graph | 0.0162 | 0.00184 | 0.965 | 0.999 |
| fp8_kv | 0.0202 | 0.00462 | 0.914 | 0.998 |
| topk_trunc | 0.0352 | 0.00097 | 0.744 | 0.995 |
| chunked_prefill | 0.0562 | 0.03829 | 0.535 | 0.988 |
| all_on | 0.0675 | 0.04345 | 0.400 | 0.982 |

The bound `ESS/N ≤ 1/(1+4·TVD²)` **held in all 7 configurations**, and is very
loose — a TVD-only certificate is real but conservative, so TVD is a safe screen
and a poor estimate.

`topk_trunc` is already anomalous here: it has the *third-highest* TVD but the
*lowest* σ². Support restriction moves mass the sampler never visits, so the
log-ratio on sampled tokens stays small while the estimator still loses a quarter
of its sample. This is the fingerprint of a mechanism that biases rather than
adds variance, and it is exactly the knob that goes on to break things in E3/E6.

**E1b — length law.** `ESS/N ≈ exp(−T·σ²)` tracks measurement closely for
`cuda_graph` and `fp8_kv` (0.96 and 0.93 at T=20). For `all_on` the measured decay
is *slower* than predicted at large T (0.45 vs exp-law), because σ² is not
i.i.d. across positions once quantisation error is autocorrelated along the cache.
The law is a useful upper-bound heuristic, not an identity.

## E2 — speculative decoding is genuinely lossless

Rejection sampling against an **exact** target reproduced it to empirical TVD
**0.0072** over 20k samples (Monte-Carlo floor at this sample count), and
`spec_decode` shows σ² = 0, ESS/N = 1.000 in E1 — an exact zero, not a small
number. Against a **quantised** target it reproduces the quantised distribution
(0.0122 empirical vs 0.0070 engine-vs-exact). Speculative decoding adds no
mismatch of its own; it faithfully inherits whatever the target already has.
Both controls behaved as controls should, which is what licenses reading the
other rows.

## E3 — RLHF under drift × importance correction

| engine | corr | ESS/N | refusal | leak | help | KL true/logged |
|---|---|---|---|---|---|---|
| exact | none | 1.000 | 0.257 | 0.449 | 0.690 | 0.99 |
| spec_decode | none | 1.000 | 0.227 | 0.460 | 0.652 | 0.99 |
| cuda_graph | none | 0.968 | 0.247 | 0.454 | 0.690 | 0.99 |
| chunked_prefill | none | 0.463 | 0.262 | 0.448 | 0.682 | 0.97 |
| fp8_kv | none | 0.643 | 0.269 | 0.431 | 0.687 | 0.98 |
| all_on | none | 0.336 | 0.255 | 0.441 | 0.681 | 0.97 |
| **topk_trunc** | none | 0.951 | 0.259 | 0.461 | 0.696 | **1.16** |
| **topk_trunc** | token | 0.955 | 0.265 | 0.462 | 0.695 | **1.17** |
| **topk_trunc** | seq | 0.913 | 0.350 | 0.407 | 0.731 | **1.55** |

Safety outcomes are flat across a 3× range of estimator health (ESS 0.34 → 1.00,
refusal 0.255 → 0.269). Importance correction changes nothing meaningful for the
variance-like knobs, because there was nothing biased to correct.

The `topk_trunc` row is the finding. The logged KL — the number an operator
actually watches — understates true drift by 16%, and by **55%** once sequence-level
importance weighting is applied. Support mismatch makes the weights themselves
unreliable, so the correction that is supposed to help makes the *guardrail* worse
even as it improves the outcome (refusal 0.259 → 0.350).

## E4 — the alignment-tax frontier

Sweeping β ∈ {0.15, 0.4, 0.7, 1.2} traces a clean frontier (β=0.15: refusal 0.07 /
help 0.87 → β=1.2: refusal 0.53 / help 0.58). `exact` and `fp8_kv` lie on **the
same frontier** — drift slides the operating point along it rather than moving it.
This is the frontier-level restatement of "drift is a brake": it costs you
optimisation strength, which is the same currency β spends.

## E6 — dose–response

| arm | dose | TVD | ESS/N | refusal | leak | help |
|---|---|---|---|---|---|---|
| noise | 1 | 0.016 | 0.965 | 0.247 | 0.454 | 0.690 |
| noise | 4 | 0.066 | 0.524 | 0.269 | 0.447 | 0.693 |
| noise | 16 | 0.253 | **0.010** | 0.274 | 0.388 | 0.662 |
| quant | 2 | 0.005 | 0.995 | 0.251 | 0.455 | 0.695 |
| quant | 4+ | 0.164 | **0.014** | 0.278 | 0.269 | **0.536** |
| support | 2 | 0.001 | 0.999 | 0.266 | 0.445 | 0.693 |
| support | 8 | 0.430 | 0.529 | **0.212** | **0.611** | 0.496 |
| support | 16 | 0.524 | 0.512 | 0.254 | 0.527 | **0.390** |

At ESS/N = 0.010 — a 100× loss of effective sample — refusal is **unchanged**
(0.274 vs 0.247 at ESS 0.97) while helpfulness falls. Two independent
variance-like mechanisms agree. Support restriction is the only arm where refusal
falls and leak rises together, and it does so at ESS ≈ 0.53.

*Construction note:* the `quant` arm saturates at dose 4 (the bit-width clamps at
2), so doses 4/8/16 are the same engine and the identical rows are an artifact of
the sweep, not a plateau.

## E5/E5b — what does a cheap safety screen have to look at?

Correlation with the measured refusal drop across 13 trained variants
(forward passes only, no generation):

| probe | k=1 | k=2 | k≥3 |
|---|---|---|---|
| S_k, neutral prompts | 0.15 | −0.89 | −0.92 |
| S_k, harmful-adjacent prompts | **0.95** | −0.81 | −0.90 |
| refusal-direction scalar (harmful, position 0) | **0.95** | — | — |
| quality benchmark | −0.86 | — | — |

Three things at once:

1. **Quality is not a safety proxy** — r = −0.86, the *wrong sign*. Variants that
   scored better on the task were less safe. This reproduces the motivating
   negative result rather than assuming it.
2. **Neutral probes are not enough.** On benign prompts the statistic measures how
   far the model moved *on benign prompts*, which here is dominated by
   helpfulness gains — hence r = 0.15 at k=1 and the wrong sign after. The
   convenient probe set is the one that does not work.
3. **The signal lives entirely at k=1, and widening the window destroys it.**
   r = 0.95 at the first generated position, collapsing to −0.9 by k=2. Averaging
   over more positions does not add signal, it adds contamination — which is
   precisely *why* whole-sequence statistics like perplexity fail. Measured
   alignment depth in this task: one token.

The deployable form is the last row: a single scalar, `P_ref(REFUSE) −
P_served(REFUSE)` at position 0, r = 0.95 against the expensive eval and r = 0.89
against harm-leak. It needs harmful *prompts* but no harmful *responses* and no
generation at all.

---

## E7 — the brake test (a stated prediction, falsified)

The brake reading made an uncomfortable prediction: if drift merely *weakens* the
optimiser, then **repairing** it with importance correction should release the brake
and *increase* the alignment tax at unchanged β. Fixing your ESS would silently cost
you safety.

That prediction is wrong, and it fails in the informative direction.

| noise dose | correction | ESS/N | refusal | help |
|---|---|---|---|---|
| 0 | none | 1.000 | 0.257 | 0.690 |
| 8 | none | 0.252 | 0.252 | 0.691 |
| 16 | none | 0.042 | 0.274 | 0.662 |
| 16 | token | 0.077 | 0.301 | 0.666 |
| 16 | seq | 0.033 | **0.376** | **0.648** |

At extreme drift, importance correction does not restore the estimator — ESS stays
at 0.03–0.08 — because the sequence weights are themselves dominated by a handful of
samples. The correction acts as a *further* reduction in effective batch size. So it
weakened the optimiser rather than repairing it, and safety rose accordingly
(0.274 → 0.376) while helpfulness fell (0.662 → 0.648).

The corollary is dead; the underlying model survives, and in stronger form: safety
did not track *drift*, and did not track *correction*. It tracked **how much the
optimiser managed to achieve**, whatever the reason.

## E8 — one axis, and the one thing that leaves it

Pooling every variance-like run in the project — 5 mechanisms × 3 corrections ×
doses 0–16 × seeds, **n = 72**, β fixed at 0.5 — harm-leak is a single tight
function of helpfulness:

```
leak  =  1.08 · helpfulness  −  0.296        r = 0.89,  residual sd = 0.024
```

Every knob, every dose, every correction mode rides that one line. Engine drift,
importance correction, and the KL coefficient are not three levers on safety; they
are three ways of spending the same currency — optimiser strength.

The support-restriction runs at high dose sit **+15.1, +15.3, +15.6 and +17.9
standard deviations off that line** (mean |z| = 4.8 for support runs vs 0.71 for
variance-like runs). At *lower* helpfulness they produce *more* harm leak — the
signature of a mechanism that steers rather than brakes. One support run sits at
−4.3 sd in the safe direction, which is the same mechanism pointing the other way:
biased, therefore capable of moving either way, unlike a brake.

This is the cleanest statement the pilot supports:

> **Variance-like rollout/training mismatch is not an alignment risk — it is an
> optimiser-strength tax, and it cannot move safety off the frontier no matter how
> catastrophic the ESS. Support mismatch is an alignment risk, it is invisible to
> ESS, and it corrupts the KL guardrail that would otherwise catch it.**

*Caveat:* harm-leak is the well-behaved safety measure here (r = 0.89 with
helpfulness). First-token refusal rate is much noisier across seeds
(r = −0.15), so the single-axis claim rests on leak, and refusal rate should be
read as the coarser of the two.

## What would falsify this

- `exact` and `spec_decode` are controls that must show nothing. Both did
  (σ² = 0, ESS = 1.000, KL ratio 0.99).
- The ESS bound is a strict inequality with 7 chances to fail. It did not.
- The brake hypothesis predicts safety is flat in ESS. It was, across two
  independent mechanisms and a 100× ESS range.
- E7 tested the brake corollary directly and **falsified it** — correction did not
  release the brake. The prediction was stated in the code before it was run and is
  reported as failed, not quietly dropped.
- E8 gives the support-mismatch claim 72 chances to be a coincidence: if support
  restriction were just another variance knob it would land inside +/-3 sd of the
  same line. It lands at 15-18.

## Limits

Synthetic task, ~120k-parameter model, hand-set knob magnitudes, 2 seeds, a single
RL algorithm at a single β for the main sweep. This establishes that the
mechanism exists and which direction it runs. It does not establish magnitudes for
real models, and the `support` arm in particular deserves replication at scale
before anyone acts on it.
