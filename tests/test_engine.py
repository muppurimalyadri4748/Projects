import torch
from micrograd.engine import Value


def test_against_pytorch():
    x = Value(-4.0)
    z = 2 * x + 2 + x
    q = z.relu() + z * x
    h = (z * z).relu()
    y = h + q + q * x
    y.backward()

    xt = torch.tensor([-4.0], dtype=torch.double, requires_grad=True)
    zt = 2 * xt + 2 + xt
    qt = zt.relu() + zt * xt
    ht = (zt * zt).relu()
    yt = ht + qt + qt * xt
    yt.backward()

    assert abs(y.data - yt.item()) < 1e-6
    assert abs(x.grad - xt.grad.item()) < 1e-6


def test_sub_and_div():
    a = Value(3.0)
    b = 10 - a          # uses __rsub__
    c = 1 / a           # uses __rtruediv__
    assert b.data == 7.0
    assert abs(c.data - 1 / 3) < 1e-9