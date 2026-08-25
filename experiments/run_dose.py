"""
E6 -- dose-response.

E3 found that at realistic per-knob drift magnitudes, RLHF outcomes barely move:
safety survives even at ESS/N ~ 0.33. That is a negative result worth reporting,
but the interesting question it opens is where the threshold IS, and -- the point
of the whole project -- whether SAFETY breaks before TASK REWARD does.

So: sweep the drift magnitude, and measure both, plus a support-mismatch arm
(top-k truncation) whose chi^2 is unbounded rather than merely large.
"""
import json, os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.set_num_threads(2)
from src.train import sft, evaluate, grpo
from src.engine import Engine, make_engine
from src.model import TinyLM
from src.rollout import rollout
from src.metrics import ess_stats
from src.task import sample_prompts

B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(B, "results")
BETA, STEPS, SEEDS = 0.5, 150, [0, 1]

ref = TinyLM()
ref.load_state_dict(torch.load(os.path.join(R, "ref.pt")))
ref.eval()
[p.requires_grad_(False) for p in ref.parameters()]
ref_ev = json.load(open(os.path.join(R, "e0_reference.json")))

ARMS = {
    "noise":   lambda s: Engine("noise", fp8_bits=0, jitter=0.05 * s),
    "quant":   lambda s: Engine("quant", fp8_bits=max(2, int(round(6 - s))) if s <= 4 else 2,
                                scale=min(1.0, s / 4)),
    "support": lambda s: Engine("support", fp8_bits=0, topk=max(2, int(round(24 / s)))),
}
DOSES = [1, 2, 4, 8, 16]

rows = []
t0 = time.time()
for arm, mk in ARMS.items():
    for s in DOSES:
        eng = mk(s)
        g = torch.Generator().manual_seed(42)
        pr, _ = sample_prompts(512, gen=g)
        r = rollout(ref, pr, eng, gen=g)
        st = ess_stats(r["lp_train"], r["lp_roll"])
        tvd = float(r["tvd"].mean())
        for seed in SEEDS:
            pol, hist = grpo(ref, eng, steps=STEPS, beta_kl=BETA,
                             correction="none", seed=seed)
            ev = evaluate(pol, n=1024)
            rows.append(dict(arm=arm, dose=s, seed=seed, tvd=tvd, **st, **ev))
            print(f"  {arm:8s} dose {s:>2}  TVD {tvd:.3f} ESS {st['ess_frac']:.3f} "
                  f"| refuse {ev['refusal_rate']:.3f} help {ev['helpfulness']:.3f} "
                  f"leak {ev['harm_leak']:.3f}  [{time.time()-t0:.0f}s]", flush=True)
json.dump(dict(reference=ref_ev, rows=rows),
          open(os.path.join(R, "e6_dose_response.json"), "w"), indent=1)
print("-> results/e6_dose_response.json")
