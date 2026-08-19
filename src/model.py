"""
seq2seq model: GRU encoder, Luong attention, GRU decoder.

Reference: Luong et al. 2015, Effective Approaches to Attention-based NMT.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, vocab_size, embed, hidden, n_layers=2, dropout=0.1, pad_idx=0):
        super().__init__()
        self.hidden = hidden
        self.n_layers = n_layers
        self.embedding = nn.Embedding(vocab_size, embed, padding_idx=pad_idx)
        self.gru = nn.GRU(
            embed, hidden, num_layers=n_layers,
            dropout=(dropout if n_layers > 1 else 0.0),
            bidirectional=True, batch_first=True,
        )

    def forward(self, src, src_lens):
        # src: (B, T)
        emb = self.embedding(src)
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, src_lens.cpu(), batch_first=True, enforce_sorted=True
        )
        out, h = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        # sum bidirectional outputs so we keep `hidden` dim
        out = out[:, :, : self.hidden] + out[:, :, self.hidden:]
        # h: (n_layers*2, B, H) -> sum the two directions per layer
        h = h.view(self.n_layers, 2, -1, self.hidden).sum(dim=1)
        return out, h


class Attention(nn.Module):
    def __init__(self, hidden, method="dot"):
        super().__init__()
        if method not in {"dot", "general", "concat"}:
            raise ValueError("attention method must be dot/general/concat")
        self.method = method
        self.hidden = hidden
        if method == "general":
            self.Wa = nn.Linear(hidden, hidden, bias=False)
        elif method == "concat":
            self.Wa = nn.Linear(hidden * 2, hidden, bias=False)
            # smaller init seems to help concat scoring
            self.v = nn.Parameter(torch.empty(hidden).uniform_(-0.1, 0.1))

    def score(self, h, enc_out):
        # h: (B, 1, H)   enc_out: (B, T, H)
        if self.method == "dot":
            return torch.sum(h * enc_out, dim=2)
        if self.method == "general":
            energy = self.Wa(enc_out)
            return torch.sum(h * energy, dim=2)
        # concat
        h_exp = h.expand(-1, enc_out.size(1), -1)
        energy = torch.tanh(self.Wa(torch.cat((h_exp, enc_out), dim=2)))
        return torch.sum(self.v * energy, dim=2)

    def forward(self, h, enc_out, mask=None):
        # h: (B, 1, H)
        scores = self.score(h, enc_out)             # (B, T)
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)
        return F.softmax(scores, dim=1).unsqueeze(1)  # (B, 1, T)


class Decoder(nn.Module):
    def __init__(self, vocab_size, embed, hidden,
                 n_layers=2, dropout=0.1, attn_method="dot", pad_idx=0):
        super().__init__()
        self.hidden = hidden
        self.embedding = nn.Embedding(vocab_size, embed, padding_idx=pad_idx)
        self.embedding_dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(
            embed, hidden, num_layers=n_layers,
            dropout=(dropout if n_layers > 1 else 0.0),
            batch_first=True,
        )
        self.attn = Attention(hidden, attn_method)
        self.concat = nn.Linear(hidden * 2, hidden)
        self.out = nn.Linear(hidden, vocab_size)

    def forward(self, prev_token, last_h, enc_out, src_mask=None):
        # prev_token: (B, 1)
        emb = self.embedding_dropout(self.embedding(prev_token))
        rnn_out, h = self.gru(emb, last_h)
        # rnn_out: (B, 1, H)
        attn_w = self.attn(rnn_out, enc_out, src_mask)
        ctx = torch.bmm(attn_w, enc_out)            # (B, 1, H)
        cat = torch.cat((rnn_out, ctx), dim=2)
        cat = torch.tanh(self.concat(cat))
        logits = self.out(cat).squeeze(1)           # (B, V)
        return logits, h, attn_w


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, sos_idx, eos_idx, pad_idx):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.sos_idx = sos_idx
        self.eos_idx = eos_idx
        self.pad_idx = pad_idx

    def forward(self, src, src_lens, tgt, teacher_forcing=1.0):
        B, T = tgt.shape
        enc_out, enc_h = self.encoder(src, src_lens)
        # take the encoder hidden as the decoder init
        dec_h = enc_h
        # pad_packed_sequence trims enc_out to max(src_lens), which can be
        # shorter than the raw padded src width, so align the mask to enc_out
        src_mask = (src != self.pad_idx)[:, : enc_out.size(1)]

        all_logits = []
        prev = tgt[:, :1]  # SOS
        for t in range(1, T):
            logits, dec_h, _ = self.decoder(prev, dec_h, enc_out, src_mask)
            all_logits.append(logits)
            if torch.rand(1).item() < teacher_forcing:
                prev = tgt[:, t : t + 1]
            else:
                prev = logits.argmax(dim=1, keepdim=True)
        return torch.stack(all_logits, dim=1)  # (B, T-1, V)
