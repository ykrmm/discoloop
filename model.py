"""Looped GPT with the DiscoLoop re-entry (Fu et al. 2026, Eq. 2, 4-6).

  vanilla loop   H(k+1) = f(H(k)),  H(0) = W[x] + P            (n_loops > 1, disco off)
  no loop        n_layer = K x (looped block depth), n_loops = 1 (untied baseline)
  DiscoLoop      H(k+1) = f(H~(k)),  H~(k+1) = H(k+1) + alpha * RMSNorm(Phi(H(k+1)))
                 Phi(h) = softmax(W ln_f(h) / tau) W   (soft decode, then re-encode; the
                 LM head is read through the final norm, as everywhere else in the model)
                 alpha = fixed scalar, or learned gate sigmoid(<w, Phi(h)> + b)  (Eq. 6)
                 no re-entry after the last loop.

skip_answer: no re-entry at the position that predicts the answer (Zhang & Chen 2026,
App. A.4). Without it, loop 2 can copy the answer that loop 1 decoded there.

Base block: pre-LN GPT-2 block (GELU MLP of width 4d), learned absolute positions, output
layer tied to the token embedding, no dropout. Init as Zhang & Chen (App. A.1): PyTorch
default for linear layers, N(0, 0.02) for embeddings.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int
    block_size: int
    n_layer: int = 4
    n_loops: int = 2
    n_head: int = 4
    n_embd: int = 256
    disco: bool = False
    gate: str = "fixed"          # "fixed" (alpha) or "learned" (Eq. 6)
    alpha: float = 1.0
    tau: float = 1.0
    skip_answer: bool = False


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n_head = c.n_head
        self.c_attn = nn.Linear(c.n_embd, 3 * c.n_embd)
        self.c_proj = nn.Linear(c.n_embd, c.n_embd)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (z.view(B, T, self.n_head, -1).transpose(1, 2)
                   for z in self.c_attn(x).split(C, dim=2))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.c_proj(y.transpose(1, 2).reshape(B, T, C))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln_1, self.attn = nn.LayerNorm(c.n_embd), Attention(c)
        self.ln_2 = nn.LayerNorm(c.n_embd)
        self.mlp = nn.Sequential(nn.Linear(c.n_embd, 4 * c.n_embd), nn.GELU(approximate="tanh"),
                                 nn.Linear(4 * c.n_embd, c.n_embd))

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class LoopGPT(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.wte = nn.Embedding(c.vocab_size, c.n_embd)
        self.wpe = nn.Embedding(c.block_size, c.n_embd)
        nn.init.normal_(self.wte.weight, 0.0, 0.02)
        nn.init.normal_(self.wpe.weight, 0.0, 0.02)
        self.h = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.ln_f = nn.LayerNorm(c.n_embd)
        if c.disco:
            self.disco_norm = nn.RMSNorm(c.n_embd, eps=1e-6)   # with a learnable gain
            if c.gate == "learned":
                self.disco_gate = nn.Linear(c.n_embd, 1)
            elif c.gate != "fixed":
                raise ValueError(f"gate must be 'fixed' or 'learned', got {c.gate!r}")

    def readout(self, h):
        """Next-token logits from a hidden state (tied LM head)."""
        return F.linear(self.ln_f(h), self.wte.weight)

    def reentry(self, h, answer_pos=None):
        p = F.softmax(self.readout(h).float() / self.c.tau, dim=-1)
        phi = (p @ self.wte.weight.float()).to(h.dtype)
        a = torch.sigmoid(self.disco_gate(phi)) if self.c.gate == "learned" else self.c.alpha
        add = a * self.disco_norm(phi)
        if self.c.skip_answer:
            if answer_pos is None:
                raise ValueError("skip_answer needs answer_pos")
            keep = torch.ones(h.shape[:2], dtype=h.dtype, device=h.device)
            keep[torch.arange(h.size(0), device=h.device), answer_pos] = 0
            add = add * keep.unsqueeze(-1)
        return h + add

    def forward(self, idx, answer_pos=None, n_loops=None):
        """Logits (B, T, V) after n_loops loops, and the hidden state after each loop (before
        any re-entry). answer_pos (B,) is needed with skip_answer."""
        K = self.c.n_loops if n_loops is None else n_loops
        h = self.wte(idx) + self.wpe(torch.arange(idx.size(1), device=idx.device))
        states = []
        for k in range(K):
            for block in self.h:
                h = block(h)
            states.append(h)
            if self.c.disco and k < K - 1:
                h = self.reentry(h, answer_pos)
        return self.readout(h), states
