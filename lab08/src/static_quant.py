"""Step 3: post-training static quantization of the baseline, calibrated on 500 random training images,
plus an ablation showing why the calibration subset must represent real data."""
import torch

from common import ckpt_path, env_line, load_config, mean_std, tee_results, write_csv  # adds lab07/src to sys.path
from bench import measure, model_fn
from data import load_tensors
from engine import evaluate, logits_of
from quant import calibration_subset, file_bytes, fuse_pairs, set_backend, static_quant
from variants import load_variant

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def act_scales(q):
    net = q.module.net
    return {"input_scale": float(q.quant.scale), "conv1_scale": float(net.conv1.scale),
            "fc1_scale": float(net.fc1.scale)}


if __name__ == "__main__":
    cfg = load_config()
    qc, lat, d = cfg["quant"], cfg["latency"], cfg["data"]
    backend = qc["backend"]
    set_backend(backend)
    data = load_tensors(cfg, torch.device("cpu"))
    x_tr, y_tr = data["train"]
    x1 = data["test"][0][:1].clone()
    calib, idx = calibration_subset(x_tr, qc["calib_images"], qc["calib_seed"])
    rows, abl = [], []
    with tee_results("static_quant.txt"):
        print(env_line())
        print(f"backend {backend}; qconfig {torch.ao.quantization.get_default_qconfig(backend)}")
        print(f"calibration: {qc['calib_images']} random training images (seed {qc['calib_seed']}), class counts "
              f"{torch.bincount(y_tr[idx], minlength=10).tolist()}")
        print("fused: " + ", ".join("+".join(p) for p in fuse_pairs(load_variant(cfg, "baseline"))))

        accs, agree = {"fp32": [], "static int8": []}, []
        for seed in cfg["seeds"]:
            m = load_variant(cfg, "baseline", seed)
            q = static_quant(m, calib, backend)
            accs["fp32"].append(evaluate(m, data["test"])[1])
            accs["static int8"].append(evaluate(q, data["test"])[1])
            agree.append((logits_of(m, data["test"][0]).argmax(1) == logits_of(q, data["test"][0]).argmax(1))
                         .float().mean().item())
        fp32 = load_variant(cfg, "baseline", 42)
        sq = static_quant(fp32, calib, backend)
        print(f"\nquantized model (seed 42):\n{sq}")
        sizes = {"fp32": file_bytes(fp32, ckpt_path(cfg, "baseline_fp32_s42")),
                 "static int8": file_bytes(sq, ckpt_path(cfg, "baseline_static_s42"))}
        times = {th: measure({"fp32": model_fn(fp32, x1), "static int8": model_fn(sq, x1)},
                             lat["warmup"], lat["rounds"], lat["runs"], threads=th) for th in lat["threads"]}
        print(f"\ntest accuracy over seeds {cfg['seeds']}; size and latency of seed 42; batch 1")
        print(f"{'model':<12} {'test acc %':>15} {'file MB':>8} " +
              " ".join(f"{f'{th} thr ms':>10} {'p95':>6}" for th in lat["threads"]))
        for k in accs:
            mu, sd = mean_std([100 * a for a in accs[k]])
            row = {"model": k, "acc_mean": mu, "acc_std": sd, "file_bytes": sizes[k]}
            for th in lat["threads"]:
                row[f"cpu{th}_ms"], row[f"cpu{th}_p95"] = times[th][k]["median"], times[th][k]["p95"]
            rows.append(row)
            print(f"{k:<12} {mu:>7.2f} +- {sd:<4.2f} {sizes[k] / 1e6:>8.3f} " +
                  " ".join(f"{row[f'cpu{th}_ms']:>10.3f} {row[f'cpu{th}_p95']:>6.3f}" for th in lat["threads"]))
        dd = [100 * (b - a) for a, b in zip(accs["fp32"], accs["static int8"])]
        print(f"accuracy change per seed, pp: {' '.join(f'{x:+.2f}' for x in dd)}; top-1 agreement with fp32 "
              f"{' '.join(f'{100 * a:.2f}%' for a in agree)}")
        print(f"size {sizes['fp32'] / sizes['static int8']:.2f}x smaller; speed-up " +
              ", ".join(f"{th} thread(s) {times[th]['fp32']['median'] / times[th]['static int8']['median']:.2f}x"
                        for th in lat["threads"]))

        # ---- calibration-set ablation (baseline seed 42, same weights, only the calibration data changes)
        n = qc["calib_images"]
        g = torch.Generator().manual_seed(1)
        black = (0 - d["mean"]) / d["std"]
        white = (1 - d["mean"]) / d["std"]
        sets = {f"{n} random train images, seed {s}": calibration_subset(x_tr, n, s)[0]
                for s in qc["calib_repeat_seeds"]}
        sets.update({
            "10 random train images": calib[:10],
            f"{n} images of one class ({CLASSES[1]})": x_tr[y_tr == 1][:n],
            f"{n} images of one class ({CLASSES[8]})": x_tr[y_tr == 8][:n],
            f"{n} Gaussian-noise images, std 1": torch.randn(n, 1, 28, 28, generator=g),
            f"{n} Gaussian-noise images, std 10 (range too wide)": torch.randn(n, 1, 28, 28, generator=g) * 10,
            f"{n} black images (range too narrow)": torch.full((n, 1, 28, 28), black),
            f"{n} white images": torch.full((n, 1, 28, 28), white),
        })
        print(f"\ncalibration-set ablation: baseline seed 42 ({100 * accs['fp32'][0]:.2f} % fp32), static int8, "
              f"only the calibration data changes")
        print(f"{'calibration set':<52} {'test acc %':>10} {'input scale':>12} {'conv1 scale':>12} {'fc1 scale':>10}")
        for name, cx in sets.items():
            q = static_quant(fp32, cx, backend)
            r = {"calibration_set": name, "test_acc": evaluate(q, data["test"])[1], **act_scales(q)}
            abl.append(r)
            print(f"{name:<52} {100 * r['test_acc']:>10.2f} {r['input_scale']:>12.4f} {r['conv1_scale']:>12.4f} "
                  f"{r['fc1_scale']:>10.4f}")
        rnd = [100 * r["test_acc"] for r in abl if "random train images, seed" in r["calibration_set"]]
        mu, sd = mean_std(rnd)
        print(f"{len(rnd)} different random {n}-image subsets: {mu:.2f} +- {sd:.2f} %")
    write_csv(rows, "static_quant.csv")
    write_csv(abl, "calibration_ablation.csv")
