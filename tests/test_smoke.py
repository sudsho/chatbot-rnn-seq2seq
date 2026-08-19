"""
Keep the tiny-CPU smoke path covered by pytest so it can't rot.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import smoke  # noqa: E402


def test_synthetic_pairs_deterministic():
    pairs = smoke.build_synthetic_pairs()
    assert len(pairs) > 0
    # response is the prompt content reversed
    q, a = pairs[0]
    assert a.split() == list(reversed(q.split()))


def test_smoke_runs_end_to_end(capsys):
    smoke.main()
    out = capsys.readouterr().out
    assert "SMOKE OK" in out
    assert "shape checks passed" in out
    assert "loss decreased" in out
