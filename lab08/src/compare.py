"""Step 5: baseline, pruned, distilled, dynamic quant, static quant, pruned+quant, distilled+quant in one
table (+ extras), accuracy vs latency and accuracy vs size plots."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import torch

from common import (MUTED, RESULTS_DIR, SERIES, SURFACE, ckpt_path, env_line, load_config, mean_std,  # adds lab07/src
                    read_csv, style_axes, tee_results, write_csv)
from bench import measure, model_fn
from data import load_tensors
from engine import evaluate
from models import n_params, total_macs
from onnx_export import session
from quant import calibration_subset, dynamic_quant, file_bytes, set_backend, static_quant
from variants import load_variant

# (label, fp32 source, precision, required by the lab)
VARIANTS = [
    ("baseline", "baseline", "fp32", True),
    ("pruned", "pruned", "fp32", True),
    ("distilled", "distilled", "fp32", True),
    ("dynamic quant", "baseline", "dynamic int8", True),
    ("static quant", "baseline", "static int8", True),
    ("pruned+quant", "pruned", "static int8", True),
    ("distilled+quant", "distilled", "static int8", True),
    ("pruned+dynamic", "pruned", "dynamic int8", False),
    ("distilled+dynamic", "distilled", "dynamic int8", False),
]
FAMILY_COLOR = {"baseline": SERIES[0], "pruned": SERIES[1], "distilled": SERIES[2]}
MARKER = {"fp32": "o", "dynamic int8": "s", "static int8": "^"}


def slug(label):
    return label.replace("+", "_").replace(" ", "_")


def build(src_model, precision, calib, backend):
    if precision == "fp32":
        return src_model
    if precision == "dynamic int8":
        return dynamic_quant(src_model)
    return static_quant(src_model, calib, backend)


if __name__ == "__main__":
    cfg = load_config()
    qc, lat = cfg["quant"], cfg["latency"]
    set_backend(qc["backend"])
    data = load_tensors(cfg, torch.device("cpu"))
    calib, _ = calibration_subset(data["train"][0], qc["calib_images"], qc["calib_seed"])
    x1 = data["test"][0][:1].clone()
    rows = []
    with tee_results("compare.txt"):
        print(env_line())
        print(f"backend {qc['backend']}; static int8 calibrated on {qc['calib_images']} random training images; "
              f"accuracy: mean +- std over seeds {cfg['seeds']}; size and latency: seed 42, batch 1, all models in "
              f"one benchmark ({lat['rounds']} rounds x {lat['runs']} runs, shuffled order)")
        models42 = {}
        for label, src, prec, req in VARIANTS:
            accs = []
            for seed in cfg["seeds"]:
                m = build(load_variant(cfg, src, seed), prec, calib, qc["backend"])
                accs.append(evaluate(m, data["test"])[1])
                if seed == 42:
                    models42[label] = m
            fp = load_variant(cfg, src, 42)
            mu, sd = mean_std([100 * a for a in accs])
            rows.append({"variant": label, "source": src, "precision": prec, "required": req,
                         "params": n_params(fp), "macs": total_macs(fp), "acc_mean": mu, "acc_std": sd,
                         "acc_s42": 100 * accs[cfg["seeds"].index(42)],
                         "file_bytes": file_bytes(models42[label], ckpt_path(cfg, f"cmp_{slug(label)}_s42"))})
        onnx = {r["model"]: r for r in read_csv("onnx_export.csv")}["baseline"]
        ort_label = "baseline ONNX Runtime"
        rows.append({"variant": ort_label, "source": "baseline", "precision": "fp32 (ORT)",
                     "required": False, "params": rows[0]["params"], "macs": rows[0]["macs"],
                     "acc_mean": 100 * float(onnx["acc_ort"]), "acc_std": "", "acc_s42": 100 * float(onnx["acc_ort"]),
                     "file_bytes": int(onnx["onnx_bytes"])})
        a = x1.numpy()
        for th in lat["threads"]:
            fns = {k: model_fn(m, x1) for k, m in models42.items()}
            sess = session(ckpt_path(cfg, "baseline_s42", ".onnx"), th)  # same benchmark as the PyTorch models
            fns[ort_label] = lambda s=sess: s.run(None, {"x": a})
            t = measure(fns, lat["warmup"], lat["rounds"], lat["runs"], threads=th)
            for r in rows:
                r[f"cpu{th}_ms"], r[f"cpu{th}_p95"] = t[r["variant"]]["median"], t[r["variant"]]["p95"]

        base = rows[0]
        th0, th1 = lat["threads"]
        md = [f"| Variant | Precision | Params | MACs (M) | Test acc (%) | Δ acc (pp) | File (MB) | Size × | "
              f"Latency {th0} thr (ms) | Speed-up × | Latency {th1} thr (ms) |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            if r["acc_std"] != "":
                acc, delta = f"{r['acc_mean']:.2f} ± {r['acc_std']:.2f}", r["acc_mean"] - base["acc_mean"]
            else:  # single model (seed 42): compare with the fp32 baseline of the same seed
                acc, delta = f"{r['acc_mean']:.2f} (seed 42)", r["acc_s42"] - base["acc_s42"]
            md.append(f"| {r['variant']}{'' if r['required'] else ' *'} | {r['precision']} | {r['params']:,} | "
                      f"{r['macs'] / 1e6:.2f} | {acc} | {delta:+.2f} | "
                      f"{r['file_bytes'] / 1e6:.3f} | {base['file_bytes'] / r['file_bytes']:.1f} | "
                      f"{r[f'cpu{th0}_ms']:.3f} | {base[f'cpu{th0}_ms'] / r[f'cpu{th0}_ms']:.2f} | "
                      f"{r[f'cpu{th1}_ms']:.3f} |")
        md.append("\n\\* extra rows, not required by the lab. ONNX Runtime: the exported fp32 baseline of seed 42 "
                  "(accuracy from results/onnx_export.csv, Δ against the PyTorch seed-42 model), timed in the same "
                  "benchmark as the other rows.")
        (RESULTS_DIR / "compare.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        print("\n" + "\n".join(md))
    write_csv(rows, "compare.csv")

    plot = [r for r in rows if r["precision"] != "fp32 (ORT)"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), facecolor=SURFACE)
    for ax, key, xl, title in [(axes[0], f"cpu{th0}_ms", f"latency per image, ms (batch 1, {th0} CPU thread)",
                                "Accuracy vs latency"),
                               (axes[1], "file_bytes", "model file, MB (log scale)", "Accuracy vs size")]:
        scale = 1e6 if key == "file_bytes" else 1.0

        def val(r, key=key, scale=scale):
            return r[key] / scale
        for r in plot:
            ax.errorbar(val(r), r["acc_mean"], yerr=r["acc_std"], fmt=MARKER[r["precision"]], markersize=9,
                        color=FAMILY_COLOR[r["source"]], mec="white", mew=1.5, ecolor=FAMILY_COLOR[r["source"]],
                        elinewidth=1, zorder=3)
        for fam in FAMILY_COLOR:
            band = sorted([r for r in plot if r["source"] == fam], key=val)
            for k, r in enumerate(band):
                off, ha = [((0, 10), "center"), ((0, -17), "center"), ((10, -3), "left")][k % 3]
                ax.annotate(r["variant"], (val(r), r["acc_mean"]), xytext=off, textcoords="offset points",
                            fontsize=8.5, color=MUTED, ha=ha)
        ax.margins(x=0.18, y=0.25)
        ax.set_facecolor(SURFACE)
        style_axes(ax, title, xl, "Fashion-MNIST test accuracy, % (mean ± std, 3 seeds)")
    axes[1].set_xscale("log")
    handles = [Line2D([], [], marker="o", ls="", color=c, markersize=9, label=f) for f, c in FAMILY_COLOR.items()]
    handles += [Line2D([], [], marker=mk, ls="", color=MUTED, markersize=9, label=p) for p, mk in MARKER.items()]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=9, labelcolor=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(RESULTS_DIR / "compare.png", dpi=150, facecolor=SURFACE)
