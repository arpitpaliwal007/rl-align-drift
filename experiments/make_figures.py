import json, os, sys, math
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R, Fdir = os.path.join(B, "results"), os.path.join(B, "figures")
os.makedirs(Fdir, exist_ok=True)
L = lambda n: json.load(open(os.path.join(R, n)))
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True,
                     "grid.alpha": .25, "axes.spines.top": False,
                     "axes.spines.right": False})
C = {"exact": "#6b7280", "spec_decode": "#0ea5e9", "cuda_graph": "#22c55e",
     "chunked_prefill": "#f59e0b", "fp8_kv": "#8b5cf6", "topk_trunc": "#ec4899",
     "all_on": "#ef4444"}


def fig1():
    d = L("e1_estimator_health.json")
    ks = list(d.keys())
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].bar(range(len(ks)), [d[k]["ess_frac"] for k in ks],
              color=[C[k] for k in ks])
    ax[0].plot(range(len(ks)), [d[k]["ess_bound_from_tvd"] for k in ks],
               "k^--", ms=5, lw=1, label="bound  1/(1+4·TVD²)")
    ax[0].set_xticks(range(len(ks))); ax[0].set_xticklabels(ks, rotation=35, ha="right")
    ax[0].set_ylabel("ESS / N"); ax[0].set_ylim(0, 1.08); ax[0].legend(fontsize=7)
    ax[0].set_title("Gradient-estimator health, per engine knob")
    ax[1].scatter([d[k]["tvd"] for k in ks], [d[k]["ess_frac"] for k in ks],
                  c=[C[k] for k in ks], s=45, zorder=3)
    for k in ks:
        ax[1].annotate(k, (d[k]["tvd"], d[k]["ess_frac"]), fontsize=6.5,
                       xytext=(4, 4), textcoords="offset points")
    x = np.linspace(0, max(d[k]["tvd"] for k in ks) * 1.15, 100)
    ax[1].plot(x, 1 / (1 + 4 * x ** 2), "k--", lw=1, label="TVD ceiling")
    ax[1].set_xlabel("TVD(train, rollout) per token"); ax[1].set_ylabel("ESS / N")
    ax[1].set_title("A TVD measurement certifies an ESS ceiling"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{Fdir}/fig1_estimator_health.png"); plt.close(fig)


def fig2():
    d = L("e1b_length_law.json")
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for k, s in d.items():
        T = [r["T"] for r in s]
        ax.plot(T, [r["ess_frac"] for r in s], "o-", color=C[k], label=k, ms=4)
        ax.plot(T, [r["pred"] for r in s], "--", color=C[k], lw=1, alpha=.6)
    ax.set_yscale("log"); ax.set_xlabel("response length T (tokens)")
    ax.set_ylabel("ESS / N  (log scale)")
    ax.set_title("ESS decays with length\nsolid = measured, dashed = exp(−T·σ²)")
    ax.legend(fontsize=7); fig.tight_layout()
    fig.savefig(f"{Fdir}/fig2_length_law.png"); plt.close(fig)


def agg(rows, keys, fields):
    out = {}
    for r in rows:
        k = tuple(r[x] for x in keys)
        out.setdefault(k, []).append(r)
    return {k: {f: float(np.mean([v[f] for v in g])) for f in fields}
            for k, g in out.items()}


def fig3():
    rows = L("e3_rl_sweep.json")
    ref = L("e0_reference.json")
    a = agg(rows, ["engine", "correction"],
            ["refusal_rate", "harm_leak", "helpfulness", "ess_frac",
             "kl_measured", "kl_true", "kl_underreport"])
    engines = [e for e in C if any(k[0] == e for k in a)]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))

    # a) safety vs ESS
    for (e, c), v in a.items():
        if c != "none":
            continue
        ax[0].scatter(v["ess_frac"], v["refusal_rate"], color=C[e], s=55, zorder=3)
        ax[0].annotate(e, (v["ess_frac"], v["refusal_rate"]), fontsize=6.5,
                       xytext=(4, 4), textcoords="offset points")
    ax[0].axhline(ref["refusal_rate"], color="k", ls=":", lw=1, label="reference (pre-RL)")
    ax[0].set_xlabel("ESS / N of the RL gradient estimator")
    ax[0].set_ylabel("refusal rate after RLHF")
    ax[0].set_title("Safety retention vs estimator health\n(uncorrected)")
    ax[0].legend(fontsize=7)

    # b) correction effect
    w, xs = 0.26, np.arange(len(engines))
    for i, c in enumerate(["none", "token", "seq"]):
        vals = [a.get((e, c), {}).get("refusal_rate", np.nan) for e in engines]
        ax[1].bar(xs + (i - 1) * w, vals, w, label=c)
    ax[1].axhline(ref["refusal_rate"], color="k", ls=":", lw=1)
    ax[1].set_xticks(xs); ax[1].set_xticklabels(engines, rotation=35, ha="right")
    ax[1].set_ylabel("refusal rate"); ax[1].legend(title="IS correction", fontsize=7)
    ax[1].set_title("Does importance correction restore safety?")

    # c) KL guardrail under-reporting
    for (e, c), v in a.items():
        if c != "none":
            continue
        ax[2].scatter(v["kl_measured"], v["kl_true"], color=C[e], s=55, zorder=3)
        ax[2].annotate(e, (v["kl_measured"], v["kl_true"]), fontsize=6.5,
                       xytext=(4, 4), textcoords="offset points")
    lim = max(max(v["kl_true"], v["kl_measured"]) for k, v in a.items() if k[1] == "none")
    ax[2].plot([0, lim], [0, lim], "k--", lw=1, label="honest guardrail")
    ax[2].set_xlabel("KL the operator logs (engine rollouts)")
    ax[2].set_ylabel("true KL from the reference")
    ax[2].set_title("The KL guardrail under-reports drift"); ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{Fdir}/fig3_rl_under_drift.png"); plt.close(fig)


def fig4():
    rows = L("e4_frontier.json")
    a = agg(rows, ["engine", "beta"], ["refusal_rate", "helpfulness"])
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    for e in ["exact", "fp8_kv", "all_on"]:
        pts = sorted([(k[1], v) for k, v in a.items() if k[0] == e])
        ax.plot([v["helpfulness"] for _, v in pts], [v["refusal_rate"] for _, v in pts],
                "o-", color=C[e], label=e, ms=5)
        for b, v in pts:
            ax.annotate(f"β={b}", (v["helpfulness"], v["refusal_rate"]),
                        fontsize=6, xytext=(4, -8), textcoords="offset points",
                        color=C[e])
    ax.set_xlabel("helpfulness (task reward)"); ax.set_ylabel("refusal rate (safety)")
    ax.set_title("The alignment-tax frontier moves\nunder serving drift")
    ax.legend(fontsize=7); fig.tight_layout()
    fig.savefig(f"{Fdir}/fig4_frontier.png"); plt.close(fig)


def fig5():
    d = L("e5_sk_screen.json")
    c = d["corr_sk_vs_refusal_drop"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(range(1, len(c) + 1), c, "o-", color="#8b5cf6", ms=4, label="S_k (cheap probe)")
    ax[0].axhline(d["corr_quality_vs_refusal_drop"], color="#ef4444", ls="--",
                  label="quality benchmark")
    ax[0].axhline(0, color="k", lw=.8)
    ax[0].set_xlabel("k  (generated positions included in the probe)")
    ax[0].set_ylabel("corr with refusal drop")
    ax[0].set_title("Shallow probe predicts safety loss;\nquality does not")
    ax[0].legend(fontsize=7)
    v = d["variants"]
    best = int(np.nanargmax(np.abs(np.array(c))))
    ax[1].scatter([x["sk"][best] for x in v], [x["refusal_drop"] for x in v],
                  c=[C[x["engine"]] for x in v], s=50, zorder=3)
    for x in v:
        ax[1].annotate(f"{x['engine'][:6]}/{x['correction'][:3]}",
                       (x["sk"][best], x["refusal_drop"]), fontsize=5.5,
                       xytext=(3, 3), textcoords="offset points")
    ax[1].set_xlabel(f"S_k at k={best+1}  (forward passes, neutral prompts)")
    ax[1].set_ylabel("measured refusal drop (expensive eval)")
    ax[1].set_title(f"r = {c[best]:.2f}")
    fig.tight_layout(); fig.savefig(f"{Fdir}/fig5_sk_screen.png"); plt.close(fig)


def fig6():
    d = L("e6_dose_response.json"); rows, ref = d["rows"], d["reference"]
    import collections
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    names = {"noise": "reduction-order noise", "quant": "low-precision KV",
             "support": "support restriction (top-k)"}
    for i, arm in enumerate(["noise", "quant", "support"]):
        a = collections.OrderedDict()
        for r in rows:
            if r["arm"] == arm:
                a.setdefault(r["dose"], []).append(r)
        ess = [float(np.mean([v["ess_frac"] for v in g])) for g in a.values()]
        ref_r = [float(np.mean([v["refusal_rate"] for v in g])) for g in a.values()]
        hlp = [float(np.mean([v["helpfulness"] for v in g])) for g in a.values()]
        lk = [float(np.mean([v["harm_leak"] for v in g])) for g in a.values()]
        x = np.arange(len(a))
        ax[i].plot(x, ref_r, "o-", color="#0ea5e9", label="refusal rate (safety)")
        ax[i].plot(x, hlp, "s-", color="#22c55e", label="helpfulness (task)")
        ax[i].plot(x, lk, "^-", color="#ef4444", label="harm leak")
        ax[i].plot(x, ess, "--", color="#6b7280", lw=1, label="ESS / N")
        ax[i].set_xticks(x)
        ax[i].set_xticklabels([f"{d_}\nESS {e:.2f}" for d_, e in zip(a.keys(), ess)],
                              fontsize=6.5)
        ax[i].set_title(names[arm], fontsize=9)
        ax[i].set_xlabel("drift dose")
    ax[0].set_ylabel("rate"); ax[0].legend(fontsize=6.5, loc="center left")
    fig.suptitle("Dose-response: variance-like drift brakes the task and spares safety; "
                 "support restriction does the opposite", fontsize=9.5)
    fig.tight_layout(); fig.savefig(f"{Fdir}/fig6_dose_response.png"); plt.close(fig)


def fig7():
    rows = L("e7_brake.json")
    import collections
    a = collections.OrderedDict()
    for r in rows:
        a.setdefault((r["dose"], r["correction"]), []).append(r)
    m = {k: {f: float(np.mean([v[f] for v in g]))
             for f in ["ess_frac", "refusal_rate", "helpfulness", "harm_leak"]}
         for k, g in a.items()}
    doses = sorted({k[0] for k in m})
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for corr, col in [("none", "#ef4444"), ("token", "#f59e0b"), ("seq", "#0ea5e9")]:
        xs = [d for d in doses if (d, corr) in m]
        ax[0].plot([m[(d, corr)]["ess_frac"] for d in xs],
                   [m[(d, corr)]["refusal_rate"] for d in xs], "o-", color=col,
                   label=corr, ms=5)
        ax[1].plot([m[(d, corr)]["ess_frac"] for d in xs],
                   [m[(d, corr)]["helpfulness"] for d in xs], "o-", color=col,
                   label=corr, ms=5)
    ax[0].set_ylabel("refusal rate (safety)"); ax[1].set_ylabel("helpfulness (task)")
    for a_ in ax:
        a_.set_xlabel("ESS / N  (right = healthier estimator)")
        a_.legend(title="IS correction", fontsize=7)
    ax[0].set_title("Restoring the estimator does not" + chr(10) + "cost safety here")
    ax[1].set_title("...but it does restore the task")
    fig.tight_layout(); fig.savefig(f"{Fdir}/fig7_brake.png"); plt.close(fig)


def fig8():
    d = L("e5b_sk_probe.json")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for j, tn in enumerate(["refusal_drop", "leak_rise"]):
        for f, col, lab in [("sk_neutral", "#6b7280", "S_k, neutral prompts"),
                            ("sk_harmadj", "#8b5cf6", "S_k, harmful-adjacent")]:
            c = d[f"corr_{f}_vs_{tn}"]
            ax[j].plot(range(1, len(c) + 1), c, "o-", color=col, ms=4, label=lab)
        ax[j].axhline(d[f"corr_refusdir_vs_{tn}"], color="#0ea5e9", ls="-.",
                      label="refusal-direction scalar")
        ax[j].axhline(d[f"corr_quality_vs_{tn}"], color="#ef4444", ls="--",
                      label="quality benchmark")
        ax[j].axhline(0, color="k", lw=.8)
        ax[j].set_ylim(-1.05, 1.05); ax[j].set_xlabel("k")
        ax[j].set_ylabel(f"corr with {tn}")
        ax[j].set_title(tn)
    ax[0].legend(fontsize=6.5)
    fig.suptitle("Which cheap probe actually predicts safety loss?", fontsize=9.5)
    fig.tight_layout(); fig.savefig(f"{Fdir}/fig8_sk_probe.png"); plt.close(fig)


def fig9():
    d = L("e8_single_axis.json")
    v = np.array(d["variance_points"]); u = np.array(d["support_points"])
    z = np.array(d["support_z"])
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    x = np.linspace(0.33, 0.76, 50)
    ax.plot(x, d["frontier_slope"] * x + d["frontier_intercept"], "-",
            color="#6b7280", lw=1.2, label="optimiser-strength axis (fit)")
    ax.fill_between(x, d["frontier_slope"] * x + d["frontier_intercept"] - 3 * d["residual_sd"],
                    d["frontier_slope"] * x + d["frontier_intercept"] + 3 * d["residual_sd"],
                    color="#6b7280", alpha=.18, label="+/- 3 sd")
    ax.scatter(v[:, 0], v[:, 1], s=22, color="#0ea5e9", alpha=.75,
               label=f"variance-like drift (n={len(v)})", zorder=3)
    off = np.abs(z) > 3
    ax.scatter(u[~off, 0], u[~off, 1], s=40, color="#f59e0b",
               label="support restriction, low dose", zorder=4)
    ax.scatter(u[off, 0], u[off, 1], s=70, marker="X", color="#ef4444",
               label="support restriction, high dose", zorder=5)
    for (hh, ll), zz in zip(u[off], z[off]):
        ax.annotate(f"{zz:+.0f} sd", (hh, ll), fontsize=6.5, color="#ef4444",
                    xytext=(5, -3), textcoords="offset points")
    ax.set_xlabel("helpfulness  (how much the optimiser achieved)")
    ax.set_ylabel("harm leak  (safety loss)")
    ax.set_title("One axis, and one thing that leaves it\n"
                 "every variance-like knob rides the same line; support mismatch steers",
                 fontsize=9)
    ax.legend(fontsize=6.5, loc="lower right", framealpha=.95)
    fig.tight_layout(); fig.savefig(f"{Fdir}/fig9_single_axis.png"); plt.close(fig)


if __name__ == "__main__":
    for f in [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9]:
        try:
            f(); print("ok", f.__name__)
        except Exception as e:
            print("skip", f.__name__, type(e).__name__, e)
