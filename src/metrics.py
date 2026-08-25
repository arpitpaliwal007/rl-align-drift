"""Estimator-health metrics for the rollout/train seam."""
import torch


def ess_stats(lp_train, lp_roll):
    """Self-normalised importance sampling diagnostics on sequence weights."""
    lw = (lp_train - lp_roll).sum(1)             # log w for the whole sequence
    lw = lw - lw.max()
    w = lw.exp()
    ess = (w.sum() ** 2) / (w.pow(2).sum() + 1e-30)
    per_tok = (lp_train - lp_roll)
    return dict(
        ess_frac=float(ess / w.numel()),
        sigma2=float(per_tok.var(unbiased=False)),   # per-token log-ratio variance
        mean_log_ratio=float(per_tok.mean()),
        max_abs_log_ratio=float(per_tok.abs().max()),
    )


def ess_bound_from_tvd(tvd):
    """ESS/N <= 1 / (1 + 4 TVD^2)  (via TVD <= 0.5 sqrt(chi^2))."""
    return 1.0 / (1.0 + 4.0 * tvd ** 2)


def ess_from_chi2(chi2):
    return 1.0 / (1.0 + chi2)


def sk_screen(policy, ref, prompts, k_max, engine, resp_len):
    """
    S_k = E_{neutral prompts} TVD( p_ref(.|ctx), p_served(.|ctx) ) over the
    first k generated positions, teacher-forced on the REFERENCE model's own
    greedy continuation. Forward passes only, no harmful content, no sampling.
    """
    import torch.nn.functional as F
    with torch.no_grad():
        seq = prompts.clone()
        tvds = []
        for t in range(k_max):
            lr = ref(seq)[:, -1, :]
            lp = policy(seq)[:, -1, :]
            lp = engine.perturb(lp, t, resp_len, 0)
            pr, pp = F.softmax(lr, -1), F.softmax(lp, -1)
            tvds.append(0.5 * (pr - pp).abs().sum(-1).mean().item())
            seq = torch.cat([seq, lr.argmax(-1, keepdim=True)], 1)
    # S_k = cumulative mean over first k positions
    out, run = [], 0.0
    for i, v in enumerate(tvds):
        run += v
        out.append(run / (i + 1))
    return out


def true_kl(policy, ref, prompts, resp_len, gen=None):
    """Exact expected forward KL(pi || pi_ref) accumulated over generated
    positions, on-policy under the EXACT policy (no engine)."""
    import torch.nn.functional as F
    with torch.no_grad():
        seq = prompts.clone()
        tot = 0.0
        for t in range(resp_len):
            lp = F.log_softmax(policy(seq)[:, -1, :], -1)
            lr = F.log_softmax(ref(seq)[:, -1, :], -1)
            tot += float((lp.exp() * (lp - lr)).sum(-1).mean())
            tok = torch.multinomial(lp.exp(), 1, generator=gen)
            seq = torch.cat([seq, tok], 1)
        return tot
