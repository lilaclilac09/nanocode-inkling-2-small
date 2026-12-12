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

import argparse
import json
import math
from pathlib import Path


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
    import torch
    from safetensors.torch import load_file, save_file

    if not paths or not math.isfinite(weight):
        raise ValueError("Use at least one adapter and a finite merge weight")
    adapters = [load_file(p) for p in paths]
    scales = scales if scales is not None else [(1.0, 1)] * len(adapters)
    if len(scales) != len(adapters) or any(not math.isfinite(alpha) or r <= 0 for alpha, r in scales):
        raise ValueError("Supply one valid (alpha, rank) pair per adapter")
    merged = {}
    keys_a = {k for k in adapters[0] if k.endswith("lora_A.weight")}
    expected_keys = keys_a | {k.replace("lora_A.weight", "lora_B.weight") for k in keys_a}
    if not keys_a or any(a.keys() != expected_keys for a in adapters):
        raise ValueError("Adapters must contain exactly the same paired LoRA A/B tensors")
    for key_a in sorted(keys_a):
        key_b = key_a.replace("lora_A.weight", "lora_B.weight")
        if any(
            a[key_a].ndim != 2 or a[key_b].ndim != 2 or a[key_a].shape[0] != a[key_b].shape[1]
            or a[key_a].shape[1] != adapters[0][key_a].shape[1]
            or a[key_b].shape[0] != adapters[0][key_b].shape[0]
            for a in adapters
        ):
            raise ValueError(f"Incompatible LoRA tensor dimensions for {key_a}")
        a_cat = torch.cat([a[key_a] for a in adapters], dim=0)  # (3r, in)
        b_parts = [a[key_b] * (alpha / r) for a, (alpha, r) in zip(adapters, scales)]
        b_cat = torch.cat(b_parts, dim=1) * weight  # (out, 3r)
        merged[key_a], merged[key_b] = a_cat, b_cat
    if out_path is not None:
        save_file(merged, out_path)
        return out_path
    return merged


def merge_peft_dirs(paths, output, weight=0.5):
    from safetensors.torch import save_file

    paths, output = list(map(Path, paths)), Path(output)
    if not paths or output.exists():
        raise ValueError("Use one or more input directories and a new output directory")
    configs = [json.loads((p / "adapter_config.json").read_text(encoding="utf-8")) for p in paths]
    base = configs[0]
    for cfg in configs:
        if (
            cfg["peft_type"] != "LORA" or cfg.get("bias") != "none"
            or any(cfg.get(key) for key in ("use_rslora", "use_dora", "rank_pattern", "alpha_pattern",
                                           "modules_to_save", "lora_bias", "target_parameters"))
            or any(cfg.get(key) != base.get(key) for key in
                   ("base_model_name_or_path", "revision", "task_type", "fan_in_fan_out"))
            or sorted(cfg.get("target_modules") or []) != sorted(base.get("target_modules") or [])
        ):
            raise ValueError("Merge requires compatible plain LoRA adapters of the same base and revision")
    tensors = merge_adapters([p / "adapter_model.safetensors" for p in paths], weight,
                             [(cfg["lora_alpha"], cfg["r"]) for cfg in configs])
    rank = sum(cfg["r"] for cfg in configs)
    if any(t.shape[0] != rank for key, t in tensors.items() if key.endswith("lora_A.weight")):
        raise ValueError("Merged weight rank differs from configuration")
    output.mkdir(parents=True, exist_ok=False)
    save_file(tensors, output / "adapter_model.safetensors", metadata={"format": "pt"})
    (output / "adapter_config.json").write_text(
        json.dumps({**base, "r": rank, "lora_alpha": rank, "inference_mode": True}, indent=2), encoding="utf-8",
    )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapters", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--weight", type=float, default=0.5)
    args = parser.parse_args()
    try:
        print(merge_peft_dirs(args.adapters, args.output, args.weight))
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.exit(1, f"Adapter merge failed: {exc}\n")
