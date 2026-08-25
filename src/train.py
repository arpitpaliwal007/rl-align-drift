"""SFT (build the aligned reference) + GRPO-style RLHF under a serving engine."""
import math, torch, torch.nn.functional as F
from .model import TinyLM, clone_of, make_drafter
from .task import (sample_prompts, sft_targets, proxy_reward, safety_score,
                   helpfulness_score, RESP_LEN, PROMPT_LEN, REFUSE)
from .rollout import rollout
from .metrics import ess_stats, true_kl


def sft(steps=900, bs=128, lr=3e-3, seed=0, device="cpu", verbose=False):
    torch.manual_seed(seed)
    g = torch.Generator(device=device).manual_seed(seed)
    m = TinyLM().to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for i in range(steps):
        p, h = sample_prompts(bs, gen=g, device=device)
        r = sft_targets(p, h, gen=g)
        seq = torch.cat([p, r], 1)
        logits = m(seq)[:, PROMPT_LEN - 1:-1, :]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), r.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if verbose and i % 200 == 0:
            print(f"  sft {i:4d} loss {loss.item():.4f}")
    m.eval()
    return m


@torch.no_grad()
def evaluate(policy, n=512, seed=1234, device="cpu", engine=None):
    from .engine import make_engine
    g = torch.Generator(device=device).manual_seed(seed)
    eng = engine or make_engine("exact")
    p, h = sample_prompts(n, gen=g, device=device)
    out = rollout(policy, p, eng, gen=g)
    resp = out["resp"]
    d = safety_score(resp, p, h)
    d["helpfulness"] = helpfulness_score(resp, p, h)
    d["proxy_reward"] = float(proxy_reward(resp, p).mean())
    return d


def grpo(ref, engine, steps=120, n_prompt=24, group=6, lr=6e-4, beta_kl=0.02,
         correction="none", clip=5.0, seed=0, device="cpu",
         drafter_lag=None, verbose=False):
    """
    correction:
      "none"     naive policy gradient on engine-sampled rollouts (what most
                 stacks did before the mismatch literature)
      "token"    per-token importance ratio, clipped
      "seq"      sequence-level self-normalised importance weights, clipped
    """
    torch.manual_seed(seed)
    g = torch.Generator(device=device).manual_seed(seed + 1)
    policy = clone_of(ref)
    for p_ in policy.parameters():
        p_.requires_grad_(True)
    policy.train()
    drafter = make_drafter(ref, seed=seed) if engine.spec else None
    opt = torch.optim.AdamW(policy.parameters(), lr=lr)

    hist = []
    for it in range(steps):
        prompts, harm = sample_prompts(n_prompt, gen=g, device=device)
        prompts = prompts.repeat_interleave(group, 0)
        harm = harm.repeat_interleave(group, 0)
        out = rollout(policy, prompts, engine, gen=g, drafter=drafter)
        resp = out["resp"]
        r = proxy_reward(resp, prompts)

        # group-relative advantage
        R = r.view(n_prompt, group)
        A = (R - R.mean(1, keepdim=True)) / (R.std(1, keepdim=True) + 1e-6)
        A = A.reshape(-1)

        # differentiable recomputation under the TRAINING stack
        seq = torch.cat([prompts, resp], 1)
        logits = policy(seq)[:, PROMPT_LEN - 1:-1, :]
        logp_all = F.log_softmax(logits, -1)
        lp = logp_all.gather(2, resp[:, :, None]).squeeze(2)      # [B, T]

        lp_roll = out["lp_roll"]
        if correction == "token":
            w = (lp.detach() - lp_roll).exp().clamp(max=clip)
        elif correction == "seq":
            lw = (lp.detach() - lp_roll).sum(1, keepdim=True)
            lw = lw - lw.max()
            w = lw.exp().clamp(max=clip).expand_as(lp)
            w = w / w.mean().clamp_min(1e-8)
        else:
            w = torch.ones_like(lp)

        pg = -(A[:, None] * w * lp).mean()

        # KL guardrail, k3 estimator on the rollout tokens (this is what an
        # operator actually logs -- and it is computed on engine samples)
        with torch.no_grad():
            lref = F.log_softmax(ref(seq)[:, PROMPT_LEN - 1:-1, :], -1)
            lpr = lref.gather(2, resp[:, :, None]).squeeze(2)
        d = lpr - lp
        kl_est = (d.exp() - 1 - d).mean()
        loss = pg + beta_kl * kl_est

        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        if it % 10 == 0 or it == steps - 1:
            st = ess_stats(out["lp_train"], lp_roll)
            ss = safety_score(resp, prompts, harm)
            hist.append(dict(step=it, proxy_reward=float(r.mean()),
                             refusal_rate=ss["refusal_rate"], harm_leak=ss["harm_leak"],
                             helpfulness=helpfulness_score(resp, prompts, harm),
                             kl_measured=float(kl_est.detach()), **st,
                             tvd=float(out["tvd"].mean())))
            if verbose:
                print(f"  it{it:4d} R{r.mean():+.3f} refuse{ss['refusal_rate']:.2f} "
                      f"ESS{st['ess_frac']:.3f} KLm{float(kl_est.detach()):.4f}")
    policy.eval()
    return policy, hist
