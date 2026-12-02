"""Step 1: quantize one weight tensor by hand (symmetric, zero-point 0), 8 / 4 / 2 bits,
per-tensor vs per-channel, then the same weight-only quantization on every layer of the model.

    scale = max|W| / qmax,  qmax = 2^(b-1) - 1   (127 / 7 / 1)
    q     = clamp(round(W / scale), -qmax, qmax)
    W_hat = q * scale
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (INK, MUTED, RESULTS_DIR, SERIES, SURFACE, env_line, load_config, mean_std, style_axes,
                    tee_results, write_csv)
from data import load_tensors
from engine import evaluate
from models import weight_layers
from variants import load_variant


def quantize_symmetric(W, bits, per_channel):
    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        scale = (W.abs().flatten(1).max(1).values / qmax).clamp_min(1e-12)
        sb = scale.view(-1, *[1] * (W.dim() - 1))
    else:
        scale = (W.abs().max() / qmax).clamp_min(1e-12)
        sb = scale
    q = torch.clamp(torch.round(W / sb), -qmax, qmax).to(torch.int8)
    return q, scale, q.float() * sb


def stats(W, W_hat, q):
    err = W - W_hat
    mse = err.pow(2).mean().item()
    return {"mse": mse, "sqnr_db": 10 * np.log10(W.pow(2).mean().item() / mse),
            "max_abs_err": err.abs().max().item(), "frac_zero": (q == 0).float().mean().item(),
            "levels_used": int(torch.unique(q).numel())}


if __name__ == "__main__":
    cfg = load_config()
    qc = cfg["quant"]
    data = load_tensors(cfg, torch.device("cpu"))
    model = load_variant(cfg, "baseline", 42)
    layer = dict(weight_layers(model))[qc["manual_layer"]]
    W = layer.weight.detach().clone()
    rows = []
    with tee_results("manual_quant.txt"):
        print(env_line())
        print(f"tensor: baseline seed 42, {qc['manual_layer']}.weight, shape {tuple(W.shape)} ({W.numel():,} weights), "
              f"min {W.min():.4f} max {W.max():.4f} max|W| {W.abs().max():.4f}")

        q8, s8, W8 = quantize_symmetric(W, 8, False)
        print(f"\nint8 per-tensor: scale = max|W| / 127 = {s8.item():.6f}, zero-point 0")
        print(f"{'W':>11} {'q':>5} {'W_hat':>11} {'error':>10}")
        for w, qq, wh in zip(W.flatten()[:6], q8.flatten()[:6], W8.flatten()[:6]):
            print(f"{w.item():>+11.6f} {qq.item():>+5d} {wh.item():>+11.6f} {(w - wh).item():>+10.2e}")
        ref = torch.fake_quantize_per_tensor_affine(W, s8.item(), 0, -127, 127)
        print(f"max |manual - torch.fake_quantize_per_tensor_affine| = {(ref - W8).abs().max().item():.1e}")
        _, s8c, W8c = quantize_symmetric(W, 8, True)
        ref = torch.fake_quantize_per_channel_affine(W, s8c, torch.zeros(len(s8c), dtype=torch.int32), 0, -127, 127)
        print(f"max |manual - torch.fake_quantize_per_channel_affine| = {(ref - W8c).abs().max().item():.1e}")

        print(f"\n{'bits':>4} {'scheme':<12} {'MSE':>10} {'SQNR dB':>8} {'max err':>9} {'% zero':>7} {'levels':>6}")
        for bits in qc["bits"]:
            for pc in (False, True):
                q, _, Wh = quantize_symmetric(W, bits, pc)
                r = {"bits": bits, "scheme": "per-channel" if pc else "per-tensor", **stats(W, Wh, q)}
                rows.append(r)
                print(f"{bits:>4} {r['scheme']:<12} {r['mse']:>10.3e} {r['sqnr_db']:>8.2f} {r['max_abs_err']:>9.4f} "
                      f"{100 * r['frac_zero']:>6.1f}% {r['levels_used']:>6}")
        r8, r4 = rows[0]["mse"], rows[2]["mse"]
        print(f"MSE ratio 4-bit / 8-bit per-tensor: {r4 / r8:.0f}  (uniform-quantizer model (127/7)^2 = "
              f"{(127 / 7) ** 2:.0f})")
        ch = W.abs().flatten(1).max(1).values
        print(f"per-channel max|W|: min {ch.min():.4f} median {ch.median():.4f} max {ch.max():.4f} "
              f"(max/min {ch.max() / ch.min():.1f}x)")

        print(f"\nevery conv/linear weight quantized the same way (biases and activations fp32), test accuracy %, "
              f"seeds {cfg['seeds']}")
        acc_rows = []
        for bits in [32] + qc["bits"]:
            for pc in ((None,) if bits == 32 else (False, True)):
                accs = []
                for seed in cfg["seeds"]:
                    m = load_variant(cfg, "baseline", seed)
                    if bits != 32:
                        with torch.no_grad():
                            for _, mod in weight_layers(m):
                                mod.weight.copy_(quantize_symmetric(mod.weight, bits, pc)[2])
                    accs.append(evaluate(m, data["test"])[1])
                mu, sd = mean_std([100 * a for a in accs])
                scheme = "fp32" if bits == 32 else ("per-channel" if pc else "per-tensor")
                acc_rows.append({"bits": bits, "scheme": scheme, "acc_mean": mu, "acc_std": sd,
                                 **{f"acc_s{s}": a for s, a in zip(cfg["seeds"], accs)}})
                print(f"  {bits:>2}-bit {scheme:<12} {mu:6.2f} +- {sd:.2f}")
    write_csv(rows, "manual_quant.csv")
    write_csv(acc_rows, "manual_quant_model.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), facecolor=SURFACE)
    ax = axes[0]
    for k, scheme in enumerate(("per-tensor", "per-channel")):
        ax.plot(qc["bits"], [r["mse"] for r in rows if r["scheme"] == scheme], marker="o", markersize=8,
                linewidth=2, color=SERIES[k], label=scheme)
    ax.set_yscale("log")
    ax.set_xticks(qc["bits"])
    ax.legend(frameon=False, labelcolor=MUTED)
    style_axes(ax, f"(a) reconstruction MSE, {qc['manual_layer']}.weight", "bit width", "MSE (log scale)")
    ax = axes[1]
    _, s4, _ = quantize_symmetric(W, 4, False)
    ax.hist(W.flatten().numpy(), bins=120, color=SERIES[0])
    for lvl in range(-7, 8):
        ax.axvline(lvl * s4.item(), color=SERIES[1], linewidth=1)
    style_axes(ax, "(b) weights and the 15 int4 per-tensor levels", "weight value", "count")
    ax = axes[2]
    ax.bar(range(len(ch)), torch.sort(ch, descending=True).values.numpy(), color=SERIES[0], width=0.8)
    ax.axhline(W.abs().max().item(), color=SERIES[1], linewidth=2)
    ax.set_ylim(0, W.abs().max().item() * 1.15)
    ax.text(len(ch) - 1, W.abs().max().item() * 1.02, "per-tensor max|W| (one scale for all)", color=MUTED,
            fontsize=9, ha="right", va="bottom")
    style_axes(ax, "(c) channel ranges differ", "output channel (sorted)", "max |W| in the channel")
    for a in axes:
        a.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "manual_quant.png", dpi=150, facecolor=SURFACE)
