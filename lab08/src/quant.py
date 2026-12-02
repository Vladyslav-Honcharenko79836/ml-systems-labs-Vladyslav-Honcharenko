"""Post-training quantization helpers (eager mode, torch.ao.quantization) for the Lab 7 CNNs."""
import copy

import torch
import torch.ao.quantization as tq
from torch import nn


def set_backend(backend):
    assert backend in torch.backends.quantized.supported_engines, torch.backends.quantized.supported_engines
    torch.backends.quantized.engine = backend


def fuse_pairs(model):
    """Conv/Linear directly followed by ReLU inside model.net -> fused into one quantized op."""
    names, mods = list(model.net._modules), model.net._modules
    return [[a, b] for a, b in zip(names, names[1:])
            if isinstance(mods[a], (nn.Conv2d, nn.Linear)) and isinstance(mods[b], nn.ReLU)]


def dynamic_quant(model):
    """int8 weights for nn.Linear, activation scale computed per input at run time; convs stay fp32."""
    return tq.quantize_dynamic(copy.deepcopy(model).cpu().eval(), {nn.Linear}, dtype=torch.qint8)


@torch.no_grad()
def static_quant(model, calib_x, backend, batch=100):
    """Fuse -> QuantStub/DeQuantStub around the model -> observers -> calibration -> int8 kernels.
    Weights int8 per-channel symmetric, activations uint8 per-tensor with ranges fixed by calib_x."""
    m = copy.deepcopy(model).cpu().eval()
    tq.fuse_modules(m.net, fuse_pairs(m), inplace=True)
    q = tq.QuantWrapper(m).eval()
    q.qconfig = tq.get_default_qconfig(backend)
    tq.prepare(q, inplace=True)
    for i in range(0, len(calib_x), batch):
        q(calib_x[i:i + batch])
    tq.convert(q, inplace=True)
    return q


def calibration_subset(x_train, n, seed):
    idx = torch.randperm(len(x_train), generator=torch.Generator().manual_seed(seed))[:n]
    return x_train[idx], idx


def file_bytes(model, path):
    """Size of the serialized state_dict - what would be shipped to the device."""
    torch.save(model.state_dict(), path)
    return path.stat().st_size
