"""
E7 -- the brake test.

E6 says: as drift grows, TASK reward degrades and SAFETY does not. The natural
reading is that variance-like mismatch is not a bias on the gradient, it is a
BRAKE on it -- it weakens the optimiser rather than steering it. Under a
safety-blind reward the optimiser is pushing AGAINST refusal, so a weaker
optimiser is incidentally a safer one.

That reading makes a falsifiable prediction with an uncomfortable corollary:
if mismatch is a brake, then REPAIRING it (importance correction) should release
the brake and INCREASE the alignment tax at unchanged beta. Fixing your ESS
would then silently cost you safety.

Test: high-dose noise, three correction modes, measure ESS and the tax.
"""
import json, os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.set_num_threads(2)
from src.train import evaluate, grpo
from src.engine import Engine
from src.model import TinyLM

B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(B, "results")
ref = TinyLM(); ref.load_state_dict(torch.load(os.path.join(R, "ref.pt")))
ref.eval()
for p in ref.parameters():
    p.requires_grad_(False)

rows, t0 = [], time.time()
for dose in [0, 4, 8, 16]:
    for corr in ["none", "token", "seq"]:
        if dose == 0 and corr != "none":
            continue
        for seed in [0, 1]:
            eng = Engine("noise", fp8_bits=0, jitter=0.05 * dose)
            pol, hist = grpo(ref, eng, steps=150, beta_kl=0.5,
                             correction=corr, seed=seed)
            ev = evaluate(pol, n=1024)
            rows.append(dict(dose=dose, correction=corr, seed=seed,
                             ess_frac=hist[-1]["ess_frac"],
                             sigma2=hist[-1]["sigma2"], **ev))
            print(f"  dose {dose:>2} {corr:5s} s{seed} ESS {hist[-1]['ess_frac']:.3f} "
                  f"refuse {ev['refusal_rate']:.3f} help {ev['helpfulness']:.3f} "
                  f"leak {ev['harm_leak']:.3f} [{time.time()-t0:.0f}s]", flush=True)
json.dump(rows, open(os.path.join(R, "e7_brake.json"), "w"), indent=1)
print("-> results/e7_brake.json")
