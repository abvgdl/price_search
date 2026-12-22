"""Small permutation-equivariant listwise networks with explicit NumPy gradients."""

import numpy as np
from scipy.special import softmax


class Net:
    def __init__(self, kind, width, experts, seed, h=16):
        self.kind = kind
        self.rng = np.random.default_rng(seed)
        self.params = {}

        def layer(tag, a, b):
            self.params[tag] = self.rng.normal(0, (2 / (a + b)) ** 0.5, (a, b)).astype("f")
            self.params[tag + "_b"] = np.zeros(b, "f")

        layer("embed", width, h)
        if kind == "moe":
            layer("gate", 2 * h, experts)
        else:
            layer("ff", 2 * h if kind == "sets" else h, h)
            layer("out", h, 1)
            if kind == "sets":
                layer("null", h, 1)
            if kind == "attn":
                layer("qkv", h, 3 * h)
                layer("project", h, h)

    def linear(self, x, k):
        w = self.params[k]

        def back(d):
            self.grad[k] = x.reshape(-1, w.shape[0]).T @ d.reshape(-1, w.shape[1])
            self.grad[k + "_b"] = d.reshape(-1, w.shape[1]).sum(0)
            return d @ w.T

        return x @ w + self.params[k + "_b"], back

    def attention(self, x, mask):
        batch, n, h = x.shape
        heads = 2
        scale = (h // heads) ** -0.5
        z, bqkv = self.linear(x, "qkv")
        q, k, v = z.reshape(batch, n, 3, heads, -1).transpose(2, 0, 3, 1, 4)
        weights = softmax(
            np.where(mask[:, None, None, :], (q @ k.swapaxes(-1, -2)) * scale, -np.inf), axis=-1
        )
        merged = (weights @ v).transpose(0, 2, 1, 3).reshape(x.shape)
        proj, bproj = self.linear(merged, "project")
        residual = x + proj
        centered = residual - residual.mean(-1, keepdims=True)
        inv = 1 / np.sqrt((centered**2).mean(-1, keepdims=True) + 1e-5)
        norm = centered * inv

        def back(d):
            dr = inv * (d - d.mean(-1, keepdims=True) - norm * (d * norm).mean(-1, keepdims=True))
            du = bproj(dr).reshape(batch, n, heads, -1).transpose(0, 2, 1, 3)
            dv = weights.swapaxes(-1, -2) @ du
            da = du @ v.swapaxes(-1, -2)
            ds = scale * weights * (da - (da * weights).sum(-1, keepdims=True))
            dq = ds @ k
            dk = ds.swapaxes(-1, -2) @ q
            dz = np.stack([dq, dk, dv], axis=1).transpose(0, 3, 1, 2, 4).reshape(z.shape)
            return dr + bqkv(dz)

        return norm, back

    def forward(self, x, mask, experts, train=False):
        self.grad = {}
        z, bembed = self.linear(x, "embed")
        hidden = np.tanh(z)
        drop = (
            (self.rng.random((len(x), 1, z.shape[-1])) >= 0.1).astype("f") / 0.9 if train else 1.0
        )
        h = hidden * drop
        avg = mask[..., None].astype("f") / mask.sum(1, dtype="f")[:, None, None]
        pool = (h * avg).sum(1, keepdims=True)

        def finish(d):
            bembed(d * drop * (1 - hidden**2))

        if self.kind == "moe":
            logits, bgate = self.linear(np.concatenate([h[:, :1], pool], -1), "gate")
            w = softmax(logits, axis=-1)
            p = (experts * w).sum(-1)

            def backward(y):
                # Derivative of -log(sum_j w_j P_j(target)).
                true = (experts * y[..., None]).sum(1, keepdims=True)
                g = w * (1 - true / np.maximum((true * w).sum(-1, keepdims=True), 1e-30)) / len(x)
                dn, dp = np.split(bgate(g), 2, -1)
                dh = dp * avg
                dh[:, :1] += dn
                finish(dh)

            return p, backward
        if self.kind == "sets":
            h = np.concatenate([h, np.broadcast_to(pool, h.shape)], -1)
        if self.kind == "attn":
            h, battn = self.attention(h, mask)
        pre, bff = self.linear(h, "ff")
        a = np.tanh(pre)
        logits, bout = self.linear(a, "out")
        if self.kind == "sets":
            logits[:, :1], bnull = self.linear(a[:, :1], "null")
        p = softmax(np.where(mask, logits[:, :, 0], -np.inf), axis=1)

        def backward(y):
            g = (p - y)[..., None] / len(x)
            if self.kind == "sets":
                dn = bnull(g[:, :1])
                g[:, 0] = 0
            da = bout(g)
            if self.kind == "sets":
                da[:, :1] += dn
            dh = bff(da * (1 - a**2))
            if self.kind == "sets":
                dh, dp = np.split(dh, 2, -1)
                dh += avg * dp.sum(1, keepdims=True)
            if self.kind == "attn":
                dh = battn(dh)
            finish(dh)

        return p, backward

    def update(self, step, state, lr=0.003):
        for k, w in self.params.items():
            g = self.grad[k]
            if k not in state:
                state[k] = (np.zeros_like(w), np.zeros_like(w))
            m, v = state[k]
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            w -= lr * ((m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8) + 0.001 * w)
