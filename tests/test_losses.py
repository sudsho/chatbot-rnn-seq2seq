import torch

from src.losses import masked_nll


def test_masked_nll_ignores_pad_positions():
    # tiny case: 1 sample, 2 timesteps, 3 vocab
    logits = torch.zeros(1, 2, 3)
    target = torch.tensor([[1, 0]])
    mask = torch.tensor([[True, False]])
    loss = masked_nll(logits, target, mask)
    # uniform softmax => -log(1/3) per active step
    expected = -torch.log(torch.tensor(1.0 / 3.0))
    assert torch.allclose(loss, expected, atol=1e-5)


def test_masked_nll_zero_when_no_unmasked():
    logits = torch.randn(2, 3, 5)
    target = torch.zeros(2, 3, dtype=torch.long)
    mask = torch.zeros(2, 3, dtype=torch.bool)
    loss = masked_nll(logits, target, mask)
    assert loss.item() == 0.0
