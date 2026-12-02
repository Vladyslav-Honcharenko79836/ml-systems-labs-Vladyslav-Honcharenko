"""Step 4: export the fp32 models to ONNX with torch.onnx.export, check that ONNX Runtime outputs match
PyTorch within 1e-4 on the whole test set, and measure ONNX Runtime latency."""
import numpy as np
import onnx
import onnxruntime as ort
import torch

from common import ckpt_path, env_line, load_config, tee_results, write_csv  # adds lab07/src to sys.path
from bench import measure, model_fn
from data import load_tensors
from engine import logits_of
from variants import NAMES, load_variant


def export(model, path, opset):
    torch.onnx.export(model, torch.randn(1, 1, 28, 28), str(path), input_names=["x"], output_names=["y"],
                      opset_version=opset, dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}})
    onnx.checker.check_model(onnx.load(str(path)))


def session(path, threads):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


if __name__ == "__main__":
    cfg = load_config()
    oc, lat = cfg["onnx"], cfg["latency"]
    data = load_tensors(cfg, torch.device("cpu"))
    x_te, y_te = data["test"]
    x1 = x_te[:1].clone()
    rows = []
    with tee_results("onnx_export.txt"):
        print(env_line())
        print(f"onnx {onnx.__version__} | onnxruntime {ort.__version__} | opset {oc['opset']} | dynamic batch axis | "
              f"tolerance {oc['tolerance']:g} on all {len(y_te):,} test images")
        for name in NAMES:
            model = load_variant(cfg, name, 42)
            path = ckpt_path(cfg, f"{name}_s42", ".onnx")
            export(model, path, oc["opset"])
            graph = onnx.load(str(path)).graph
            ref = logits_of(model, x_te).numpy()
            sess = session(path, 1)
            got = np.concatenate([sess.run(None, {"x": x_te[i:i + 1000].numpy()})[0]
                                  for i in range(0, len(x_te), 1000)])
            diff = np.abs(got - ref)
            ok = bool(np.allclose(got, ref, rtol=0, atol=oc["tolerance"]))
            r = {"model": name, "onnx_bytes": path.stat().st_size, "nodes": len(graph.node),
                 "ops": " ".join(sorted({n.op_type for n in graph.node})),
                 "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()), "within_tol": ok,
                 "argmax_agree": float((got.argmax(1) == ref.argmax(1)).mean()),
                 "acc_torch": float((ref.argmax(1) == y_te.numpy()).mean()),
                 "acc_ort": float((got.argmax(1) == y_te.numpy()).mean())}
            for th in lat["threads"]:
                s = session(path, th)
                a = x1.numpy()
                t = measure({"torch": model_fn(model, x1), "ort": lambda s=s, a=a: s.run(None, {"x": a})},
                            lat["warmup"], lat["rounds"], lat["runs"], threads=th)
                r[f"torch_cpu{th}_ms"], r[f"ort_cpu{th}_ms"] = t["torch"]["median"], t["ort"]["median"]
                r[f"ort_cpu{th}_p95"] = t["ort"]["p95"]
            rows.append(r)
            print(f"\n[{name}] {path.name}: {r['onnx_bytes'] / 1e6:.3f} MB, {r['nodes']} nodes ({r['ops']})")
            print(f"  max |torch - ORT| {r['max_abs_diff']:.2e}  mean {r['mean_abs_diff']:.2e}  "
                  f"within {oc['tolerance']:g}: {'PASS' if ok else 'FAIL'}  "
                  f"argmax agreement {100 * r['argmax_agree']:.2f} %")
            print(f"  test accuracy torch {100 * r['acc_torch']:.2f} %  ORT {100 * r['acc_ort']:.2f} %")
            for th in lat["threads"]:
                print(f"  batch 1, {th} thread(s): PyTorch {r[f'torch_cpu{th}_ms']:.3f} ms  ONNX Runtime "
                      f"{r[f'ort_cpu{th}_ms']:.3f} ms (p95 {r[f'ort_cpu{th}_p95']:.3f})  "
                      f"{r[f'torch_cpu{th}_ms'] / r[f'ort_cpu{th}_ms']:.2f}x")
    write_csv(rows, "onnx_export.csv")
