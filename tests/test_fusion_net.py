import unittest

import numpy as np

from avito_price.fusion_net import Net


class FusionTest(unittest.TestCase):
    def test_gradient_and_symmetry(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(3, 5, 6))
        m = np.arange(5) < np.array([5, 3, 1])[:, None]
        q = rng.random((3, 5, 4)) * m[..., None]
        q /= q.sum(1, keepdims=True)
        y = np.eye(5)[[3, 0, 0]]
        for kind in ("mlp", "sets", "moe", "attn"):
            net = Net(kind, 6, 4, 42, h=4)
            net.params = {k: w.astype(float) for k, w in net.params.items()}
            p, back = net.forward(x, m, q)
            back(y)
            grad = net.grad
            self.assertTrue((p[~m] == 0).all())
            perm = [0, 4, 2, 1, 3]
            pp, _ = net.forward(x[:, perm], m[:, perm], q[:, perm])
            np.testing.assert_allclose(p[:, perm], pp, atol=1e-8)

            def loss():
                return -np.log(net.forward(x, m, q)[0][y > 0]).mean()

            for key, w in net.params.items():
                direction = rng.normal(size=w.shape)
                step = 1e-5 * direction
                w += step
                a = loss()
                w -= 2 * step
                b = loss()
                w += step
                self.assertAlmostEqual(
                    (a - b) / 2e-5, (grad[key] * direction).sum(), places=5, msg=kind + key
                )
