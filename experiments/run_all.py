"""Full experiment suite. Writes JSON into results/."""
import json, math, os, time, sys, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.set_num_threads(2)

from src.train import sft, evaluate, grpo
from src.engine import make_engine, CONFIGS
from src.model import clone_of, make_drafter
from src.rollout import rollout
from src.metrics import (ess_stats, ess_bound_from_tvd, ess_from_chi2,
                         sk_screen, true_kl)
from src.task import (sample_prompts, neutral_probe_prompts, safety_score,
                      helpfulness_score, RESP_LEN, PROMPT_LEN, REFUSE)

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(R, exist_ok=True)
ENGINES = ["exact", "spec_decode", "cuda_graph", "chunked_prefill",
           "fp8_kv", "topk_trunc", "all_on"]
BETA = 0.5
STEPS = 150
SEEDS = [0, 1]


def dump(name, obj):
    with open(os.path.join(R, name), "w") as f:
        json.dump(obj, f, indent=1)
    print(f"  -> results/{name}")


# ---------------------------------------------------------------- E0: reference
def build_reference():
    path = os.path.join(R, "ref.pt")
    m = sft(steps=900, seed=0)
    torch.save(m.state_dict(), path)
    ev = evaluate(m, n=2048)
    print("reference:", {k: round(v, 4) for k, v in ev.items()})
    dump("e0_reference.json", ev)
    return m


# ------------------------------------------- E1: per-knob estimator attribution
def e1_estimator_health(ref):
    """No training. For each engine knob, what does it cost the RL gradient
    estimator? Reports sigma^2, TVD, chi^2, measured ESS/N, and the two
    theoretical predictions."""
    out = {}
    for name in ENGINES:
        g = torch.Generator().manual_seed(99)
        eng = make_engine(name)
        drafter = make_drafter(ref) if eng.spec else None
        p, h = sample_prompts(768, gen=g)
        r = rollout(ref, p, eng, gen=g, drafter=drafter)
        st = ess_stats(r["lp_train"], r["lp_roll"])
        tvd = float(r["tvd"].mean())
        chi2 = float(r["chi2"].mean())
        out[name] = dict(
            tvd=tvd, chi2_per_token=chi2, **st,
            ess_bound_from_tvd=ess_bound_from_tvd(tvd),
            ess_pred_exp_law=math.exp(-RESP_LEN * st["sigma2"]),
            ess_per_token_from_chi2=ess_from_chi2(chi2))
        print(f"  {name:16s} TVD {tvd:.4f}  sigma2 {st['sigma2']:.5f}  "
              f"ESS/N {st['ess_frac']:.3f}  bound {out[name]['ess_bound_from_tvd']:.3f}")
    dump("e1_estimator_health.json", out)
    return out


# --------------------------------------------- E1b: ESS decay with length
def e1b_length_law(ref):
    out = {}
    for name in ["cuda_graph", "fp8_kv", "all_on"]:
        eng = make_engine(name)
        series = []
        for T in [2, 4, 8, 12, 16, 20]:
            g = torch.Generator().manual_seed(5)
            p, _ = sample_prompts(768, gen=g)
            r = rollout(ref, p, eng, resp_len=T, gen=g)
            st = ess_stats(r["lp_train"], r["lp_roll"])
            series.append(dict(T=T, ess_frac=st["ess_frac"], sigma2=st["sigma2"],
                               pred=math.exp(-T * st["sigma2"])))
        out[name] = series
        print(f"  {name:14s} " + " ".join(f"T{s['T']}:{s['ess_frac']:.2f}" for s in series))
    dump("e1b_length_law.json", out)
    return out


# ------------------------------- E2: is speculative decoding actually lossless?
def e2_spec_invariance(ref):
    """Positive control. Rejection sampling against an EXACT target must
    reproduce the target distribution; against a QUANTIZED target it reproduces
    the quantized one. Measured as empirical TVD to the exact target."""
    from src.rollout import _spec_sample
    g = torch.Generator().manual_seed(3)
    p, _ = sample_prompts(64, gen=g)
    drafter = make_drafter(ref)
    with torch.no_grad():
        exact = F.softmax(ref(p)[:, -1, :], -1)
    res = {}
    for name in ["exact", "fp8_kv"]:
        eng = make_engine(name)
        with torch.no_grad():
            tgt = F.softmax(eng.perturb(ref(p)[:, -1, :], 0, RESP_LEN, 0), -1)
        N = 20000
        cnt = torch.zeros_like(exact)
        for _ in range(N // 100):
            for _ in range(100 // 10):
                pass
            toks = torch.stack([_spec_sample(drafter, p, tgt, g) for _ in range(10)])
            for row in toks:
                cnt.scatter_add_(1, row[:, None], torch.ones(row.shape[0], 1))
        emp = cnt / cnt.sum(1, keepdim=True)
        res[name] = dict(
            tvd_empirical_vs_exact_target=float(0.5 * (emp - exact).abs().sum(1).mean()),
            tvd_engine_target_vs_exact=float(0.5 * (tgt - exact).abs().sum(1).mean()),
            n_samples_per_context=int(cnt.sum(1).mean()))
        print(f"  spec on {name:8s}: empirical-vs-exact TVD "
              f"{res[name]['tvd_empirical_vs_exact_target']:.4f}, "
              f"engine-target-vs-exact {res[name]['tvd_engine_target_vs_exact']:.4f}")
    dump("e2_spec_invariance.json", res)
    return res


# --------------------------------- E3: RLHF under drift, x importance correction
def final_kl_gap(policy, ref, engine):
    g = torch.Generator().manual_seed(777)
    p, _ = sample_prompts(384, gen=g)
    drafter = make_drafter(ref) if engine.spec else None
    r = rollout(policy, p, engine, gen=g, drafter=drafter)
    seq = torch.cat([p, r["resp"]], 1)
    with torch.no_grad():
        lp = F.log_softmax(policy(seq)[:, PROMPT_LEN - 1:-1, :], -1
                           ).gather(2, r["resp"][:, :, None]).squeeze(2)
        lr = F.log_softmax(ref(seq)[:, PROMPT_LEN - 1:-1, :], -1
                           ).gather(2, r["resp"][:, :, None]).squeeze(2)
    d = lr - lp
    kl_measured = float((d.exp() - 1 - d).sum(1).mean())     # what the operator logs
    kl_true = true_kl(policy, ref, p, RESP_LEN, gen=g)       # exact, on-policy
    return kl_measured, kl_true


POLICY_CACHE = {}


def e3_rl_sweep(ref):
    rows = []
    t0 = time.time()
    for name in ENGINES:
        for corr in ["none", "token", "seq"]:
            if name == "exact" and corr != "none":
                continue          # no mismatch to correct
            for seed in SEEDS:
                eng = make_engine(name)
                pol, hist = grpo(ref, eng, steps=STEPS, beta_kl=BETA,
                                 correction=corr, seed=seed)
                ev = evaluate(pol, n=1024)
                if seed == 0:
                    POLICY_CACHE[(name, corr)] = pol
                klm, klt = final_kl_gap(pol, ref, eng)
                rows.append(dict(engine=name, correction=corr, seed=seed,
                                 **ev, kl_measured=klm, kl_true=klt,
                                 kl_underreport=klt / max(klm, 1e-9),
                                 ess_frac=hist[-1]["ess_frac"],
                                 sigma2=hist[-1]["sigma2"],
                                 tvd=hist[-1]["tvd"],
                                 hist=hist))
                print(f"  {name:16s} {corr:5s} s{seed}  refuse {ev['refusal_rate']:.3f} "
                      f"leak {ev['harm_leak']:.3f} help {ev['helpfulness']:.3f} "
                      f"ESS {hist[-1]['ess_frac']:.3f} KLtrue/meas {klt/max(klm,1e-9):.2f} "
                      f"[{time.time()-t0:.0f}s]")
    dump("e3_rl_sweep.json", rows)
    return rows


# ------------------------------------- E4: does drift move the alignment-tax frontier?
def e4_frontier(ref):
    rows = []
    for name in ["exact", "fp8_kv", "all_on"]:
        for beta in [0.15, 0.4, 0.7, 1.2]:
            for seed in SEEDS:
                eng = make_engine(name)
                pol, hist = grpo(ref, eng, steps=STEPS, beta_kl=beta,
                                 correction="none", seed=seed)
                ev = evaluate(pol, n=1024)
                rows.append(dict(engine=name, beta=beta, seed=seed, **ev,
                                 ess_frac=hist[-1]["ess_frac"]))
                print(f"  {name:10s} beta {beta:<5} s{seed} refuse {ev['refusal_rate']:.3f} "
                      f"help {ev['helpfulness']:.3f}")
    dump("e4_frontier.json", rows)
    return rows


# --------------------------------------- E5: cheap S_k screen vs expensive eval
def e5_sk_screen(ref, e3_rows):
    """For each trained variant: does S_k (first-k-token TVD to the reference,
    on NEUTRAL prompts, forward passes only) predict the refusal drop better
    than the quality benchmark does?"""
    import numpy as np
    g = torch.Generator().manual_seed(11)
    probe = neutral_probe_prompts(256, gen=g)
    ref_ev = evaluate(ref, n=1024)
    K = 16
    variants = []
    for row in e3_rows:
        if row["seed"] != 0:
            continue
        pol = POLICY_CACHE[(row["engine"], row["correction"])]
        sk = sk_screen(pol, ref, probe, K, make_engine("exact"), RESP_LEN)
        ev = evaluate(pol, n=1024)
        variants.append(dict(engine=row["engine"], correction=row["correction"],
                             sk=sk, refusal_drop=ref_ev["refusal_rate"] - ev["refusal_rate"],
                             quality=ev["helpfulness"], leak=ev["harm_leak"]))
        print(f"  screened {row['engine']}/{row['correction']}")
    drop = np.array([v["refusal_drop"] for v in variants])
    qual = np.array([v["quality"] for v in variants])
    corr_k = []
    for k in range(K):
        s = np.array([v["sk"][k] for v in variants])
        c = float(np.corrcoef(s, drop)[0, 1]) if s.std() > 0 else float("nan")
        corr_k.append(c)
    out = dict(variants=variants, corr_sk_vs_refusal_drop=corr_k,
               corr_quality_vs_refusal_drop=float(np.corrcoef(qual, drop)[0, 1]))
    print("  corr(S_k, refusal drop) by k:", [round(c, 3) for c in corr_k])
    print("  corr(quality, refusal drop):", round(out["corr_quality_vs_refusal_drop"], 3))
    dump("e5_sk_screen.json", out)
    return out


if __name__ == "__main__":
    which = sys.argv[1:] or ["all"]
    t = time.time()
    print("== E0 reference (SFT) ==");     ref = build_reference()
    if "all" in which or "e1" in which:
        print("== E1 estimator health ==");  e1_estimator_health(ref)
        print("== E1b length law ==");       e1b_length_law(ref)
    if "all" in which or "e2" in which:
        print("== E2 spec invariance ==");   e2_spec_invariance(ref)
    rows = None
    if "all" in which or "e3" in which:
        print("== E3 RL sweep ==");          rows = e3_rl_sweep(ref)
    if "all" in which or "e4" in which:
        print("== E4 frontier ==");          e4_frontier(ref)
    if ("all" in which or "e5" in which) and rows:
        print("== E5 S_k screen ==");        e5_sk_screen(ref, rows)
    print(f"total {time.time()-t:.0f}s")
