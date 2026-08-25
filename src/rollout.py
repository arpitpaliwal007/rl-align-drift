"""Rollout under a simulated serving engine + exact recomputation under the
training stack. This is the rollout/train seam."""
import torch, torch.nn.functional as F
from .task import RESP_LEN, VOCAB


@torch.no_grad()
def rollout(policy, prompts, engine, resp_len=RESP_LEN, gen=None, drafter=None):
    """
    Returns dict with
      resp        [B, T]      sampled response tokens
      lp_train    [B, T]      log pi_train(a_t | s_t)   (exact forward pass)
      lp_roll     [B, T]      log pi_rollout(a_t | s_t) (what actually sampled)
      tvd         [B, T]      TVD(p_train, p_rollout) per position
      chi2        [B, T]      chi^2(p_train || p_rollout) per position
    """
    B = prompts.shape[0]
    dev = prompts.device
    seq = prompts.clone()
    batch_sig = int(prompts.sum().item()) % 1000003   # batch-composition signature
    LP_T, LP_R, TV, CH = [], [], [], []

    for t in range(resp_len):
        logits = policy(seq)[:, -1, :]                       # exact / training stack
        rl = engine.perturb(logits, t, resp_len, batch_sig)  # engine numerics
        p_tr = F.softmax(logits, -1)
        p_ro = F.softmax(rl, -1)

        if engine.spec and drafter is not None:
            tok = _spec_sample(drafter, seq, p_ro, gen)
        else:
            tok = torch.multinomial(p_ro, 1, generator=gen).squeeze(1)

        eps = 1e-12
        LP_T.append(torch.log(p_tr.gather(1, tok[:, None]).squeeze(1) + eps))
        LP_R.append(torch.log(p_ro.gather(1, tok[:, None]).squeeze(1) + eps))
        TV.append(0.5 * (p_tr - p_ro).abs().sum(-1))
        CH.append(((p_tr ** 2) / (p_ro + eps)).sum(-1) - 1.0)
        seq = torch.cat([seq, tok[:, None]], 1)

    return dict(
        resp=seq[:, prompts.shape[1]:],
        lp_train=torch.stack(LP_T, 1), lp_roll=torch.stack(LP_R, 1),
        tvd=torch.stack(TV, 1), chi2=torch.stack(CH, 1), seq=seq)


@torch.no_grad()
def _spec_sample(drafter, seq, p_target, gen):
    """Standard single-token speculative rejection sampling.

    Draft x ~ q; accept with prob min(1, p(x)/q(x)); on reject resample from
    the residual norm(max(p - q, 0)). Exactly distribution-preserving in p.
    """
    q = F.softmax(drafter(seq)[:, -1, :], -1)
    x = torch.multinomial(q, 1, generator=gen).squeeze(1)
    px = p_target.gather(1, x[:, None]).squeeze(1)
    qx = q.gather(1, x[:, None]).squeeze(1)
    acc = torch.rand(x.shape, generator=gen, device=x.device) < (px / (qx + 1e-12))
    resid = (p_target - q).clamp_min(0)
    tot = resid.sum(-1, keepdim=True)
    # degenerate when q == p exactly: residual is all-zero, fall back to p
    resid = torch.where(tot > 1e-9, resid / tot.clamp_min(1e-12), p_target)
    y = torch.multinomial(resid, 1, generator=gen).squeeze(1)
    return torch.where(acc, x, y)
