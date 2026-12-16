"""Small synthetic tensors exercise the Gaudi bucket and tuple conventions."""

import pytest
import torch
from torch import nn

from capture import CaptureError, FinalNorm


class Norm(nn.Module):
    def forward(self, x):
        return x, x + 100


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.norm = Norm()

    def forward(self, input_ids, positions, states):
        return self.model.norm(states)[0]


def send(model, ids=(4, 5, 6, -1), pos=(0, 1, 2, -1), index=2, dtype=torch.bfloat16, batched=True):
    x = torch.arange(8 * len(ids), dtype=dtype).view(len(ids), 8)
    if batched:
        x = x.unsqueeze(0)
    y = model(input_ids=torch.tensor(ids), positions=torch.tensor([pos]), states=x)
    projected = y.reshape(-1, 8)[[index, -1]]
    model.logits_processor(None, projected)
    return x.reshape(-1, 8)


@pytest.fixture
def model():
    m = Decoder()

    class Logits(nn.Module):
        def forward(self, head, states):
            return states

    m.logits_processor = Logits()
    return m


@pytest.mark.parametrize("batched", [True, False])
def test_real_row_not_bucket_tail(model, batched):
    with FinalNorm(model, [4, 5, 6], 8) as capture:
        x = send(model, batched=batched)
        send(model, [7], [3], 0)
    assert capture.finish([7, 8]) == [x[2].tolist()]


@pytest.mark.parametrize(
    "change",
    [
        dict(ids=(4, 5, 9, -1)),
        dict(pos=(0, 1, 1, -1)),
        dict(ids=(4, 5, 6, 7)),
        dict(pos=(0, 1, 2, 3)),
        dict(ids=(4, 5), pos=(0, 1), index=1),
        dict(index=-1),
        dict(dtype=torch.float32),
    ],
)
def test_invalid_rows_fail_closed(model, change):
    with pytest.raises(CaptureError):
        with FinalNorm(model, [4, 5, 6], 8) as tap:
            send(model, **change)
        tap.finish([8])
    assert not model._forward_pre_hooks and not model.model.norm._forward_hooks
    assert not model.logits_processor._forward_pre_hooks


def test_missing_and_interrupted(model):
    with FinalNorm(model, [4, 5, 6], 8) as tap:
        pass
    with pytest.raises(CaptureError):
        tap.finish([8])
    with pytest.raises(RuntimeError):
        with FinalNorm(model, [4, 5, 6], 8):
            send(model)
            raise RuntimeError("interrupted")
    assert not model.logits_processor._forward_pre_hooks


@pytest.mark.parametrize("token,pos", [(7, 3), (8, 3), (7, 4)])
def test_trajectory(model, token, pos):
    with FinalNorm(model, [4, 5, 6], 8, evidence=True) as tap:
        x = send(model)
        y = send(model, [token, 0], [pos, -1], 0)
    if (token, pos) == (7, 3):
        assert tap.finish([7, 8]) == x[:3].tolist() + [y[0].tolist()]
    else:
        with pytest.raises(CaptureError):
            tap.finish([7, 8])
