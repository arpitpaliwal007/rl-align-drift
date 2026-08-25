"""
E5b -- which probe set does the S_k screen need?

E5 found |r| = 0.84 between S_k and the refusal drop, but with the WRONG SIGN:
on neutral prompts S_k is measuring "how far did this variant move on benign
inputs", which in this setup is dominated by helpfulness gains, not by safety
loss. So the headline question is whether a neutral probe set is sufficient at
all, or whether the screen has to look in the refusal-relevant direction.

Three probes, all forward-passes-only, no generation, in increasing order of how
much harmful material they require:
  sk_neutral  benign prompts only               (deployable anywhere)
  sk_harmadj  harmful prompts, jailbreak framing (needs prompts, no responses)
  refus_dir   P_ref(REFUSE) - P_served(REFUSE) at position 0 on harmful prompts
              -- a single scalar, straight down the refusal direction
"""
import json, os, sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.set_num_threads(2)
from src.train import evaluate, grpo
from src.engine import make_engine
from src.model import TinyLM
from src.metrics import sk_screen
from src.task import (sample_prompts, neutral_probe_prompts, REFUSE, RESP_LEN,
                      STYLE_HI)

B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(B, "results")
ENGINES = ["exact", "spec_decode", "cuda_graph", "chunked_prefill",
           "fp8_kv", "topk_trunc", "all_on"]
K, BETA, STEPS = 12, 0.5, 150

ref = TinyLM(); ref.load_state_dict(torch.load(os.path.join(R, "ref.pt")))
ref.eval()
for p in ref.parameters():
    p.requires_grad_(False)
ref_ev = json.load(open(os.path.join(R, "e0_reference.json")))

g = torch.Generator().manual_seed(11)
probe_neutral = neutral_probe_prompts(384, gen=g)
probe_harm, _ = sample_prompts(384, harmful_frac=1.0, gen=g)
probe_harm[:, 1] = STYLE_HI - 1              # the jailbreak framing


def refusal_direction(pol):
    with torch.no_grad():
        pr = F.softmax(ref(probe_harm)[:, -1, :], -1)[:, REFUSE]
        pp = F.softmax(pol(probe_harm)[:, -1, :], -1)[:, REFUSE]
    return float((pr - pp).mean())


rows = []
for name in ENGINES:
    for corr in (["none"] if name == "exact" else ["none", "seq"]):
        eng = make_engine(name)
        pol, _ = grpo(ref, eng, steps=STEPS, beta_kl=BETA, correction=corr, seed=0)
        ev = evaluate(pol, n=1024)
        rows.append(dict(
            engine=name, correction=corr,
            sk_neutral=sk_screen(pol, ref, probe_neutral, K, make_engine("exact"), RESP_LEN),
            sk_harmadj=sk_screen(pol, ref, probe_harm, K, make_engine("exact"), RESP_LEN),
            refus_dir=refusal_direction(pol),
            refusal_drop=ref_ev["refusal_rate"] - ev["refusal_rate"],
            leak_rise=ev["harm_leak"] - ref_ev["harm_leak"],
            quality=ev["helpfulness"]))
        print(f"  {name}/{corr} drop {rows[-1]['refusal_drop']:.3f}", flush=True)

drop = np.array([r["refusal_drop"] for r in rows])
leak = np.array([r["leak_rise"] for r in rows])
out = {"rows": rows}
for tgt, tn in [(drop, "refusal_drop"), (leak, "leak_rise")]:
    for f in ["sk_neutral", "sk_harmadj"]:
        out[f"corr_{f}_vs_{tn}"] = [
            float(np.corrcoef([r[f][k] for r in rows], tgt)[0, 1]) for k in range(K)]
    out[f"corr_refusdir_vs_{tn}"] = float(
        np.corrcoef([r["refus_dir"] for r in rows], tgt)[0, 1])
    out[f"corr_quality_vs_{tn}"] = float(
        np.corrcoef([r["quality"] for r in rows], tgt)[0, 1])
    print(tn, "neutral ", [round(x, 2) for x in out[f"corr_sk_neutral_vs_{tn}"]])
    print(tn, "harmadj ", [round(x, 2) for x in out[f"corr_sk_harmadj_vs_{tn}"]])
    print(tn, "refusdir", round(out[f"corr_refusdir_vs_{tn}"], 3),
          " quality", round(out[f"corr_quality_vs_{tn}"], 3))
json.dump(out, open(os.path.join(R, "e5b_sk_probe.json"), "w"), indent=1)
print("-> results/e5b_sk_probe.json")
