"""Step 2: post-training dynamic quantization of the baseline (fbgemm)."""
import platform

import torch
from torch import nn

from common import ckpt_path, env_line, load_config, mean_std, tee_results, write_csv  # adds lab07/src to sys.path
from bench import measure, model_fn
from data import load_tensors
from engine import evaluate
from models import layer_macs, n_params, total_macs
from quant import dynamic_quant, file_bytes, set_backend
from variants import load_variant

if __name__ == "__main__":
    cfg = load_config()
    lat = cfg["latency"]
    set_backend(cfg["quant"]["backend"])
    data = load_tensors(cfg, torch.device("cpu"))
    x1 = data["test"][0][:1].clone()
    rows = []
    with tee_results("dynamic_quant.txt"):
        print(env_line())
        print(f"CPU {platform.processor()}")
        print(f"quantized engines {torch.backends.quantized.supported_engines}, backend used: "
              f"{torch.backends.quantized.engine}")
        fp32 = load_variant(cfg, "baseline", 42)
        dq = dynamic_quant(fp32)
        lin = sum(m.weight.numel() for m in fp32.modules() if isinstance(m, nn.Linear))
        macs = layer_macs(fp32)
        print(f"\nLinear weights {lin:,} of {n_params(fp32):,} parameters ({100 * lin / n_params(fp32):.1f} %), "
              f"Linear MACs {macs['fc1'] + macs['fc2']:,} of {total_macs(fp32):,} "
              f"({100 * (macs['fc1'] + macs['fc2']) / total_macs(fp32):.1f} %)")
        print("modules after quantize_dynamic(model, {nn.Linear}, qint8):")
        for name, m in dq.net.named_children():
            print(f"  {name:<8} {type(m).__module__}.{type(m).__name__}")

        accs = {"fp32": [], "dynamic int8": []}
        for seed in cfg["seeds"]:
            m = load_variant(cfg, "baseline", seed)
            accs["fp32"].append(evaluate(m, data["test"])[1])
            accs["dynamic int8"].append(evaluate(dynamic_quant(m), data["test"])[1])
        sizes = {"fp32": file_bytes(fp32, ckpt_path(cfg, "baseline_fp32_s42")),
                 "dynamic int8": file_bytes(dq, ckpt_path(cfg, "baseline_dynamic_s42"))}
        times = {th: measure({"fp32": model_fn(fp32, x1), "dynamic int8": model_fn(dq, x1)},
                             lat["warmup"], lat["rounds"], lat["runs"], threads=th) for th in lat["threads"]}
        print(f"\ntest accuracy over seeds {cfg['seeds']}; size and latency of seed 42; batch 1, "
              f"{lat['rounds']} rounds x {lat['runs']} runs, shuffled order")
        print(f"{'model':<13} {'test acc %':>15} {'file MB':>8} " +
              " ".join(f"{f'{th} thr ms':>10} {'p95':>6}" for th in lat["threads"]))
        for k in accs:
            mu, sd = mean_std([100 * a for a in accs[k]])
            row = {"model": k, "acc_mean": mu, "acc_std": sd, "file_bytes": sizes[k]}
            for th in lat["threads"]:
                row[f"cpu{th}_ms"], row[f"cpu{th}_p95"] = times[th][k]["median"], times[th][k]["p95"]
            rows.append(row)
            print(f"{k:<13} {mu:>7.2f} +- {sd:<4.2f} {sizes[k] / 1e6:>8.3f} " +
                  " ".join(f"{row[f'cpu{th}_ms']:>10.3f} {row[f'cpu{th}_p95']:>6.3f}" for th in lat["threads"]))
        d = [100 * (b - a) for a, b in zip(accs["fp32"], accs["dynamic int8"])]
        print(f"\naccuracy change per seed, pp: {' '.join(f'{x:+.2f}' for x in d)}")
        print(f"size {sizes['fp32'] / sizes['dynamic int8']:.2f}x smaller; speed-up " +
              ", ".join(f"{th} thread(s) {times[th]['fp32']['median'] / times[th]['dynamic int8']['median']:.2f}x"
                        for th in lat["threads"]))
    write_csv(rows, "dynamic_quant.csv")
