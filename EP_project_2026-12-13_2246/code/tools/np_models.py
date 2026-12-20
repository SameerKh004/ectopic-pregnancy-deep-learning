"""Eval-mode NumPy forward passes of the five trained Phase 1 networks (inputs: 4 categorical codes)."""
import math
import numpy as np
from scipy.special import erf

EPS = 1e-5


def _bn(x, d, p):
    return (x - d[p + "running_mean"]) / np.sqrt(d[p + "running_var"] + EPS) * d[p + "weight"] + d[p + "bias"]


def _ln(x, d, p):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + EPS) * d[p + "weight"] + d[p + "bias"]


def _lin(x, d, p, bias=True):
    y = x @ d[p + "weight"].T
    return y + d[p + "bias"] if bias else y


def _relu(x):
    return np.maximum(x, 0.0)


def _gelu(x):
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def _embed(xc, d, prefix="inp.embs."):
    return np.concatenate([d[f"{prefix}{i}.weight"][xc[:, i]] for i in range(xc.shape[1])], axis=1)


def mlp(xc, d, cfg):
    h = _embed(xc, d)
    for i in range(cfg["n_layers"]):
        h = _relu(_lin(h, d, f"body.{3 * i}."))
    return _lin(h, d, "head.")[:, 0]


def resnet(xc, d, cfg):
    h = _lin(_embed(xc, d), d, "first.")
    for b in range(cfg["n_blocks"]):
        z = _relu(_lin(_bn(h, d, f"blocks.{b}.norm."), d, f"blocks.{b}.lin1."))
        h = h + _lin(z, d, f"blocks.{b}.lin2.")
    return _lin(_relu(_bn(h, d, "head.0.")), d, "head.2.")[:, 0]


def dcnv2(xc, d, cfg):
    x0 = _embed(xc, d)
    xc_ = x0
    for c in range(cfg["n_cross"]):
        xc_ = x0 * _lin(xc_, d, f"cross.{c}.lin.") + xc_
    h = x0
    for i in range(cfg["n_deep"]):
        h = _relu(_lin(h, d, f"deep.{3 * i}."))
    return _lin(np.concatenate([xc_, h], axis=1), d, "head.")[:, 0]


def ft_transformer(xc, d, cfg):
    n, H, dt = xc.shape[0], cfg["n_heads"], cfg["d_token"]
    hd = dt // H
    cat = np.stack([d[f"cat_embs.{i}.weight"][xc[:, i]] for i in range(xc.shape[1])], axis=1) + d["cat_b"]
    x = np.concatenate([np.broadcast_to(d["cls"], (n, 1, dt)), cat], axis=1)          # (n, T, d)
    T = x.shape[1]
    for l in range(cfg["n_blocks"]):
        p = f"encoder.layers.{l}."
        y = _ln(x, d, p + "norm1.")
        qkv = y @ d[p + "self_attn.in_proj_weight"].T + d[p + "self_attn.in_proj_bias"]
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(n, T, H, hd).transpose(0, 2, 1, 3)
        k = k.reshape(n, T, H, hd).transpose(0, 2, 1, 3)
        v = v.reshape(n, T, H, hd).transpose(0, 2, 1, 3)
        s = q @ k.transpose(0, 1, 3, 2) / math.sqrt(hd)
        s = np.exp(s - s.max(-1, keepdims=True))
        a = s / s.sum(-1, keepdims=True)
        o = (a @ v).transpose(0, 2, 1, 3).reshape(n, T, dt)
        x = x + (o @ d[p + "self_attn.out_proj.weight"].T + d[p + "self_attn.out_proj.bias"])
        y = _ln(x, d, p + "norm2.")
        x = x + _lin(_gelu(_lin(y, d, p + "linear1.")), d, p + "linear2.")
    h = _relu(_ln(x[:, 0], d, "head.0."))
    return _lin(h, d, "head.2.")[:, 0]


def _sparsemax(z):
    zs = -np.sort(-z, axis=-1)
    k = np.arange(1, z.shape[-1] + 1)
    cs = np.cumsum(zs, axis=-1) - 1
    support = (k * zs > cs)
    kz = support.sum(-1, keepdims=True)
    tau = np.take_along_axis(cs, kz - 1, axis=-1) / kz
    return np.maximum(z - tau, 0.0)


def _glu(x, d, p, d_out):
    h = _bn(x @ d[p + "fc.weight"].T, d, p + "bn.")
    return h[:, :d_out] * (1.0 / (1.0 + np.exp(-h[:, d_out:])))


def _feature_transformer(x, d, p, d_out, n_blocks=4):
    x = _glu(x, d, f"{p}blocks.0.", d_out)
    for j in range(1, n_blocks):
        x = (x + _glu(x, d, f"{p}blocks.{j}.", d_out)) * math.sqrt(0.5)
    return x


def tabnet(xc, d, cfg):
    n_d = cfg["n_d"]
    d_h = 2 * n_d
    x = _bn(_embed(xc, d), d, "bn_in.")
    prior = np.ones_like(x)
    a = _feature_transformer(x, d, "initial.", d_h)[:, n_d:]
    out = np.zeros((x.shape[0], n_d))
    for s in range(cfg["n_steps"]):
        m = _sparsemax(_bn(a @ d[f"step_att.{s}.fc.weight"].T, d, f"step_att.{s}.bn.") * prior)
        prior = prior * (cfg["gamma"] - m)
        h = _feature_transformer(m * x, d, f"step_ft.{s}.", d_h)
        out = out + _relu(h[:, :n_d])
        a = h[:, n_d:]
    return _lin(out, d, "head.")[:, 0]


FORWARD = {"MLP": mlp, "ResNet": resnet, "DCN-V2": dcnv2, "FT-Transformer": ft_transformer, "TabNet": tabnet}


def predict(arch, xc, state, cfg):
    s = {k: v.astype(np.float64) if v.dtype == np.float32 else v for k, v in state.items()}
    logit = FORWARD[arch](np.asarray(xc, dtype=np.int64), s, cfg)
    return 1.0 / (1.0 + np.exp(-logit))
