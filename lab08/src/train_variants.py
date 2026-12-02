"""Step 0: retrain the three Lab 7 models that Lab 8 quantizes, with the Lab 7 code and settings.

  baseline  : TeacherCNN, 15 epochs                         (lab07 train_baseline.py loop)
  pruned    : filters -50 % physically removed + 3-epoch fine-tune (lab07 prune.py / prune_study.finetune)
  distilled : StudentCNN trained with the "kd" loss, teacher = baseline seed 42 (lab07 distill.py)

3 seeds each. Checkpoints -> data/lab08_ckpt/ (git-ignored).
"""
import time

import torch

from common import ckpt_path, env_line, load_config, mean_std, pick_device, seed_everything, tee_results, write_csv
from data import Batches, load_tensors
from distill import kd_manual, train_student
from engine import evaluate, logits_of, train_model
from models import make_teacher, n_params, total_macs
from prune import filters_to_keep, remove_filters
from prune_study import finetune
from variants import save_variant


def train_baseline(cfg, data, seed, device):
    b = cfg["baseline"]
    seed_everything(seed, cfg["deterministic"])
    model = make_teacher(cfg).to(device)
    batches = Batches(*data["train"], cfg["data"]["batch_size"], seed)
    t0 = time.perf_counter()
    hist = train_model(model, batches, b["epochs"], b["lr"], b["momentum"], b["weight_decay"], device,
                       val=data["val"])
    return model, hist, time.perf_counter() - t0


if __name__ == "__main__":
    cfg = load_config()
    b, p, d = cfg["baseline"], cfg["prune"], cfg["distill"]
    device = pick_device()
    data = load_tensors(cfg, device)
    rows = []
    with tee_results("train_variants.txt"):
        print(env_line())
        print(f"baseline: SGD lr {b['lr']} momentum {b['momentum']} wd {b['weight_decay']}, cosine, "
              f"{b['epochs']} epochs, batch {cfg['data']['batch_size']}, dropout {b['dropout']}")
        print(f"pruned: {int(100 * p['filter_fraction'])} % of the filters of every conv removed (L2 norm), "
              f"fine-tune {p['finetune_epochs']} epochs lr {p['finetune_lr']}")
        print(f"distilled: StudentCNN {d['widths']} hidden {d['hidden']}, loss '{d['loss']}' T={d['temperature']} "
              f"alpha={d['alpha']}, {d['epochs']} epochs lr {d['lr']}, grad clip {d['grad_clip']}, "
              f"teacher = baseline seed {d['teacher_seed']}\n")

        teachers = {}
        for seed in cfg["seeds"]:
            model, hist, secs = train_baseline(cfg, data, seed, device)
            _, test = evaluate(model, data["test"])
            save_variant(cfg, "baseline", seed, model)
            teachers[seed] = model
            rows.append({"variant": "baseline", "seed": seed, "params": n_params(model), "macs": total_macs(model),
                         "val_acc": hist[-1]["val_acc"], "test_before_ft": "", "test_acc": test,
                         "train_s": round(secs, 1)})
            print(f"baseline  seed {seed}: val {hist[-1]['val_acc']:.4f}  test {test:.4f}  {secs:.1f} s")

        for seed in cfg["seeds"]:
            base = teachers[seed]
            keep = filters_to_keep(base, p["filter_fraction"])
            model = remove_filters(base, keep, b["dropout"])
            _, before = evaluate(model, data["test"])
            t0 = time.perf_counter()
            finetune(model, cfg, data, seed, device)
            secs = time.perf_counter() - t0
            _, val = evaluate(model, data["val"])
            _, test = evaluate(model, data["test"])
            save_variant(cfg, "pruned", seed, model)
            rows.append({"variant": "pruned", "seed": seed, "params": n_params(model), "macs": total_macs(model),
                         "val_acc": val, "test_before_ft": before, "test_acc": test, "train_s": round(secs, 1)})
            print(f"pruned    seed {seed}: widths {model.widths}  test {before:.4f} -> {test:.4f} after fine-tune  "
                  f"{secs:.1f} s")

        teacher = teachers[d["teacher_seed"]]
        t_logits = logits_of(teacher, data["train"][0])
        loss = kd_manual(d["temperature"], d["alpha"])
        for seed in cfg["seeds"]:
            model, hist, secs, _ = train_student(cfg, data["train"], seed, loss, t_logits, device, d["epochs"],
                                                 d["lr"], d["grad_clip"])
            _, val = evaluate(model, data["val"])
            _, test = evaluate(model, data["test"])
            save_variant(cfg, "distilled", seed, model)
            rows.append({"variant": "distilled", "seed": seed, "params": n_params(model), "macs": total_macs(model),
                         "val_acc": val, "test_before_ft": "", "test_acc": test, "train_s": round(secs, 1)})
            print(f"distilled seed {seed}: val {val:.4f}  test {test:.4f}  {secs:.1f} s")

        print(f"\n{'variant':<10} {'params':>10} {'MACs M':>8} {'test acc %':>16}")
        for v in ("baseline", "pruned", "distilled"):
            g = [r for r in rows if r["variant"] == v]
            m, s = mean_std([100 * r["test_acc"] for r in g])
            print(f"{v:<10} {g[0]['params']:>10,} {g[0]['macs'] / 1e6:>8.2f} {m:>8.2f} +- {s:.2f}")
    write_csv(rows, "train_variants.csv")
