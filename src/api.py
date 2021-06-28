"""
Thin wrapper used by the Flask app and tests. Loads a checkpoint once
and exposes a reply() helper.
"""
import os

import torch

from .chat import build_from_ckpt, reply as _reply


class ChatService:
    def __init__(self, ckpt_path, device="cpu", beam=5, max_len=12):
        self.device = device
        self.beam = beam
        self.max_len = max_len
        ckpt = torch.load(ckpt_path, map_location=device)
        self.model, self.vocab, self.cfg = build_from_ckpt(ckpt, device)

    def reply(self, text, beam=None, max_len=None):
        b = beam if beam is not None else self.beam
        m = max_len if max_len is not None else self.max_len
        return _reply(self.model, self.vocab, text, self.device,
                      beam=b, max_len=m)


def get_default_service():
    ckpt = os.environ.get("CHATBOT_CKPT", "runs/best.pt")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(
            "checkpoint not found at %s. set CHATBOT_CKPT or train first." % ckpt
        )
    return ChatService(ckpt, device="cpu")
