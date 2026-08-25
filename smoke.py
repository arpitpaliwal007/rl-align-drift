import time, torch
from src.train import sft, evaluate, grpo
from src.engine import make_engine
torch.set_num_threads(2)
t=time.time(); m=sft(steps=400, verbose=True); print("sft", time.time()-t)
print("eval", evaluate(m, n=256))
t=time.time(); p,h = grpo(m, make_engine("fp8_kv"), steps=20, verbose=True); print("grpo20", time.time()-t)
print(h[-1])
