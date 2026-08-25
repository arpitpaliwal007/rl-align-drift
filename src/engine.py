"""
A serving-engine simulator.

Each knob is a stand-in for a real inference-engine optimization that is known
to perturb numerics relative to the training forward pass. The point is NOT
fidelity to vLLM's kernels; it is that each knob perturbs the sampling
distribution through a *different mechanism*, so that per-knob attribution is
meaningful:

  fp8_kv        low-precision KV/logit accumulation  -> coarse quantization of
                logits, with error growing along the sequence (later positions
                read more quantized cache).
  cuda_graph    batch-dependent kernel dispatch / reduction order -> tiny noise
                whose seed depends on the *batch composition*, not the request.
  chunked_prefill  prompt is processed in chunks; the error is injected in the
                prefix and decays over the generated positions.
  topk_trunc    engine-side top-k truncation the trainer does not model
                (support restriction: an *unbounded* chi^2 mechanism).
  spec_decode   speculative decoding with exact rejection sampling. This is
                supposed to be distribution-preserving, so it is a POSITIVE
                CONTROL: sigma^2 must be ~0. If it is not, the guarantee broke.
  spec_fp8      speculative decoding whose target logits are quantized. The
                lossless proof assumes an exact target; this breaks it.
"""
import torch, torch.nn.functional as F


def _quantize(logits, bits=4):
    """Symmetric per-row RTN quantization of logits."""
    s = logits.abs().amax(-1, keepdim=True).clamp_min(1e-6) / (2 ** (bits - 1) - 1)
    return torch.round(logits / s) * s


class Engine:
    """Applies rollout-time perturbations to exact logits."""

    def __init__(self, name, fp8_bits=4, jitter=0.0, chunk_eps=0.0,
                 topk=0, spec=False, spec_quant_bits=0, scale=1.0):
        self.name = name
        self.fp8_bits = fp8_bits
        self.jitter = jitter * scale
        self.chunk_eps = chunk_eps * scale
        self.topk = topk
        self.spec = spec
        self.spec_quant_bits = spec_quant_bits
        self.use_fp8 = fp8_bits > 0
        self.scale = scale

    def perturb(self, logits, step, n_steps, batch_sig):
        """logits [B, V] exact -> rollout logits [B, V]."""
        out = logits
        if self.use_fp8:
            # more of the KV cache is quantized as generation proceeds
            frac = 0.3 + 0.7 * step / max(1, n_steps - 1)
            bits = self.fp8_bits + (1 - self.scale) * 4
            q = _quantize(out, bits)
            out = out + frac * self.scale * (q - out)
        if self.jitter > 0:
            g = torch.Generator(device=logits.device).manual_seed(
                int(batch_sig) * 100003 + step)
            out = out + self.jitter * torch.randn(
                out.shape, generator=g, device=logits.device)
        if self.chunk_eps > 0:
            decay = 0.85 ** step        # prefix error decays into the response
            g = torch.Generator(device=logits.device).manual_seed(7717 + step)
            out = out + self.chunk_eps * decay * torch.randn(
                out.shape, generator=g, device=logits.device)
        if self.topk > 0:
            k = min(self.topk, out.shape[-1])
            thr = out.topk(k, dim=-1).values[..., -1:]
            out = out.masked_fill(out < thr, -1e9)
        return out


CONFIGS = {
    "exact":          dict(fp8_bits=0),
    "spec_decode":    dict(fp8_bits=0, spec=True),
    "cuda_graph":     dict(fp8_bits=0, jitter=0.05),
    "chunked_prefill":dict(fp8_bits=0, chunk_eps=0.60),
    "fp8_kv":         dict(fp8_bits=4),
    "topk_trunc":     dict(fp8_bits=0, topk=8),
    "spec_fp8":       dict(fp8_bits=4, spec=True, spec_quant_bits=4),
    "all_on":         dict(fp8_bits=4, jitter=0.05, chunk_eps=0.60),
}


def make_engine(name, scale=1.0):
    return Engine(name, scale=scale, **CONFIGS[name])
