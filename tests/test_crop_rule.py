"""Tests for the L-not-divisible-by-w cropping rule in models/SparseTSF.py.

Run from the repo root:
    python tests/test_crop_rule.py        (plain runner, prints a summary)
    python -m pytest tests/test_crop_rule.py   (if pytest is installed)

What is checked (see docs/spec.md, "共同設定"):
  1. w = 24, L = 720, H in {96,192,336,720}, linear and mlp: the new model is
     bit-identical to the original upstream model (outputs, gradients, and the
     parameters after several Adam steps with lr 0.02).
  2. w that does not divide L or H (7, 17, ...): output shape is (B, H, C),
     parameter shapes are n -> m, and short training runs with finite,
     decreasing loss.
  3. Only the last n*w input points are used: changing the earlier points
     does not change the output.
"""
import os
import sys
from types import SimpleNamespace

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.SparseTSF import Model as NewModel  # noqa: E402


class OriginalModel(nn.Module):
    """Frozen copy of models/SparseTSF.py at upstream commit 956823c (reference)."""

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.period_len = configs.period_len
        self.d_model = configs.d_model
        self.model_type = configs.model_type
        self.seg_num_x = self.seq_len // self.period_len
        self.seg_num_y = self.pred_len // self.period_len
        self.conv1d = nn.Conv1d(in_channels=1, out_channels=1, kernel_size=1 + 2 * (self.period_len // 2),
                                stride=1, padding=self.period_len // 2, padding_mode="zeros", bias=False)
        if self.model_type == 'linear':
            self.linear = nn.Linear(self.seg_num_x, self.seg_num_y, bias=False)
        elif self.model_type == 'mlp':
            self.mlp = nn.Sequential(
                nn.Linear(self.seg_num_x, self.d_model),
                nn.ReLU(),
                nn.Linear(self.d_model, self.seg_num_y)
            )

    def forward(self, x):
        batch_size = x.shape[0]
        seq_mean = torch.mean(x, dim=1).unsqueeze(1)
        x = (x - seq_mean).permute(0, 2, 1)
        x = self.conv1d(x.reshape(-1, 1, self.seq_len)).reshape(-1, self.enc_in, self.seq_len) + x
        x = x.reshape(-1, self.seg_num_x, self.period_len).permute(0, 2, 1)
        if self.model_type == 'linear':
            y = self.linear(x)
        elif self.model_type == 'mlp':
            y = self.mlp(x)
        y = y.permute(0, 2, 1).reshape(batch_size, self.enc_in, self.pred_len)
        y = y.permute(0, 2, 1) + seq_mean
        return y


L, C, B = 720, 7, 8


def cfg(w, H, model_type='linear', enc_in=C):
    return SimpleNamespace(seq_len=L, pred_len=H, enc_in=enc_in, period_len=w,
                           d_model=128, model_type=model_type)


def periodic_batch(H, true_period=24, seed=0):
    """Synthetic multichannel series with a daily-like period plus noise."""
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(L + H, dtype=torch.float32)
    phase = torch.rand(B, 1, C, generator=g) * 6.28
    offset = torch.randint(0, 1000, (B, 1, 1), generator=g).float()
    s = torch.sin(2 * torch.pi * (t.view(1, -1, 1) + offset) / true_period + phase)
    s = s + 0.1 * torch.randn(B, L + H, C, generator=g)
    return s[:, :L], s[:, L:]


def test_w24_bit_identical_to_original():
    for model_type in ['linear', 'mlp']:
        for H in [96, 192, 336, 720]:
            torch.manual_seed(0)
            ref = OriginalModel(cfg(24, H, model_type))
            new = NewModel(cfg(24, H, model_type))
            new.load_state_dict(ref.state_dict())  # same shapes, so this must load

            x, y = periodic_batch(H)
            out_ref, out_new = ref(x), new(x)
            assert torch.equal(out_ref, out_new), (model_type, H, 'forward differs')

            # gradients and several optimizer steps must also match exactly
            opt_ref = torch.optim.Adam(ref.parameters(), lr=0.02)
            opt_new = torch.optim.Adam(new.parameters(), lr=0.02)
            for step in range(5):
                xb, yb = periodic_batch(H, seed=step + 1)
                for m, opt in [(ref, opt_ref), (new, opt_new)]:
                    opt.zero_grad()
                    nn.functional.mse_loss(m(xb), yb).backward()
                    opt.step()
            for (k, p_ref), (_, p_new) in zip(ref.state_dict().items(), new.state_dict().items()):
                assert torch.equal(p_ref, p_new), (model_type, H, k, 'params differ after training')


def test_non_divisible_w_shapes_and_training():
    for model_type in ['linear', 'mlp']:
        for w in [7, 17, 5, 23, 25, 48, 168]:
            for H in [96, 720]:
                torch.manual_seed(0)
                m = NewModel(cfg(w, H, model_type))
                n, mm = L // w, -(-H // w)
                assert m.seg_num_x == n and m.seg_num_y == mm
                if model_type == 'linear':
                    assert tuple(m.linear.weight.shape) == (mm, n)
                assert m.conv1d.kernel_size[0] == 1 + 2 * (w // 2)

                x, y = periodic_batch(H)
                out = m(x)
                assert out.shape == (B, H, C), (w, H, out.shape)

                opt = torch.optim.Adam(m.parameters(), lr=0.02)
                losses = []
                for step in range(30):
                    xb, yb = periodic_batch(H, seed=step + 1)
                    opt.zero_grad()
                    loss = nn.functional.mse_loss(m(xb), yb)
                    loss.backward()
                    opt.step()
                    losses.append(loss.item())
                assert all(torch.isfinite(torch.tensor(losses))), (model_type, w, H)
                assert losses[-1] < losses[0], (model_type, w, H, losses[0], losses[-1])


def test_only_last_nw_points_are_used():
    for w in [7, 17]:
        torch.manual_seed(0)
        m = NewModel(cfg(w, 96))
        x, _ = periodic_batch(96)
        dropped = L - (L // w) * w  # 720 % 7 = 6, 720 % 17 = 6
        assert dropped > 0
        x2 = x.clone()
        x2[:, :dropped, :] += 100.0  # perturb only the points that should be cropped
        assert torch.equal(m(x), m(x2)), w


def test_single_channel():
    m = NewModel(cfg(17, 96, enc_in=1))
    out = m(torch.randn(3, L, 1))
    assert out.shape == (3, 96, 1)


if __name__ == '__main__':
    tests = [v for k, v in list(globals().items()) if k.startswith('test_')]
    failed = 0
    for t in tests:
        try:
            t()
            print('PASS', t.__name__)
        except AssertionError as e:
            failed += 1
            print('FAIL', t.__name__, e)
    print('{} passed, {} failed'.format(len(tests) - failed, failed))
    sys.exit(1 if failed else 0)
