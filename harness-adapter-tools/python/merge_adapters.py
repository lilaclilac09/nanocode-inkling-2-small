"""Super-adapter merge: combine LoRA adapters trained on different harnesses.

From Hugging Face's harness-adapters-at-scale recipe
(https://huggingface.co/blog/harness-adapters-at-scale):

- The three adapters' weight updates are nearly orthogonal (cosine
  similarity about 0.01-0.02), the best case for merging.
- Merge with PEFT combination_type="cat": concatenate lora_A along the
  rank dimension and lora_B along the columns. Then
  B_cat @ A_cat == B1@A1 + B2@A2 + B3@A3, so scaling one side by w gives
  w * (dW1 + dW2 + dW3). HF compared w = 1/3, 1/2, 1 and kept 1/2.
- The merged adapter has rank 3 * r (96 for three r=32 adapters).

Requires torch + safetensors. Not yet run against real adapters.
"""

import torch
from safetensors.torch import load_file, save_file


def merge_adapters(paths, weight=0.5, scales=None, out_path=None):
    """Merge LoRA adapters from safetensors files.

    paths: list of adapter .safetensors paths (same architecture, same rank).
    weight: merge weight w (0.5 in the HF recipe).
    scales: optional list of (alpha, r) per adapter; each adapter's own
        alpha/r scaling is folded into its B before merging. Defaults to 1.0.
    out_path: if given, save the merged adapter there and return the path.

    Returns the merged state dict. Save it and set the merged adapter's
    scaling alpha = r (so scaling = 1.0) when loading it.
    """
    adapters = [load_file(p) for p in paths]
    scales = scales or [(1.0, 1)] * len(adapters)
    merged = {}
    for key_a in [k for k in adapters[0] if k.endswith("lora_A.weight")]:
        key_b = key_a.replace("lora_A.weight", "lora_B.weight")
        a_cat = torch.cat([a[key_a] for a in adapters], dim=0)  # (3r, in)
        b_parts = [a[key_b] * (alpha / r) for a, (alpha, r) in zip(adapters, scales)]
        b_cat = torch.cat(b_parts, dim=1) * weight  # (out, 3r)
        merged[key_a], merged[key_b] = a_cat, b_cat
    if out_path is not None:
        save_file(merged, out_path)
        return out_path
    return merged
