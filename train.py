"""Train one model on the two-graph multi-hop task and log ID / OOD accuracy.

    uv run python train.py configs/symbolic/disco_skip.yaml --seed 0

Writes runs/<name>/s<seed>/metrics.jsonl (one line per evaluation) and final.pt.
"""

import argparse
import contextlib
import json
import math
import os
import time

import torch
import torch.nn.functional as F
import yaml

from data import make_dataset
from model import Config, LoopGPT

EVAL_MAX = 2000      # examples evaluated per split (test splits have at most 2000)


def to_tensors(examples, pad, device):
    """x (N, L) right-padded tokens (answer last), answer position (N,) in the input x[:, :-1],
    bridge (N,) and bridge position (N,) (-1 for atomic facts)."""
    L = max(len(t) for t, *_ in examples)
    x = torch.full((len(examples), L), pad, dtype=torch.long)
    for i, (t, *_) in enumerate(examples):
        x[i, :len(t)] = torch.tensor(t)
    ans_pos = torch.tensor([len(t) - 2 for t, *_ in examples])
    bridge = torch.tensor([-1 if b is None else b for _, b, _, _ in examples])
    bridge_pos = torch.tensor([p for _, _, p, _ in examples])
    return x.to(device), ans_pos.to(device), bridge.to(device), bridge_pos.to(device)


def lr_at(step, total, t):
    """Linear warmup, then cosine decay to min_lr_ratio x lr."""
    if step < t["warmup_steps"]:
        return t["lr"] * (step + 1) / t["warmup_steps"]
    lo = t["lr"] * t["min_lr_ratio"]
    progress = min(1.0, (step - t["warmup_steps"]) / max(1, total - t["warmup_steps"]))
    return lo + 0.5 * (t["lr"] - lo) * (1 + math.cos(math.pi * progress))


def loss_fn(model, x, ans_pos, pad, kind, amp):
    inp, tgt = x[:, :-1], x[:, 1:]
    with amp():
        logits, _ = model(inp, answer_pos=ans_pos)
    rows = torch.arange(len(x), device=x.device)
    if kind == "answer":           # predict the final token only (DiscoLoop, Sec. 3.1)
        return F.cross_entropy(logits[rows, ans_pos].float(), tgt[rows, ans_pos])
    if kind == "all":              # next-token loss on every token
        return F.cross_entropy(logits.float().flatten(0, 1), tgt.flatten(), ignore_index=pad)
    raise ValueError(f"loss must be 'answer' or 'all', got {kind!r}")


@torch.no_grad()
def evaluate(model, data, pad, amp, bs=4096):
    """Accuracy at the answer position; for multi-hop splits also the Stage-1 accuracy (LM head
    read after loop 1) and the logit lens of the first bridge after loop 1 (Table 1)."""
    model.eval()
    out = {}
    W = model.wte.weight.float()
    for name, (x, ans_pos, bridge, bridge_pos) in data.items():
        acc, acc1, p_b, cos_b = [], [], [], []
        for i in range(0, len(x), bs):
            xb, ab, bb, pb = x[i:i + bs], ans_pos[i:i + bs], bridge[i:i + bs], bridge_pos[i:i + bs]
            rows = torch.arange(len(xb), device=x.device)
            inp, y = xb[:, :-1], xb[rows, ab + 1]
            with amp():
                logits, states = model(inp, answer_pos=ab)
            acc.append((logits[rows, ab].argmax(-1) == y).float())
            if model.c.n_loops > 1:
                acc1.append((model.readout(states[0][rows, ab]).argmax(-1) == y).float())
            if bb[0] >= 0 and model.c.n_loops > 1:     # multi-hop split
                h1 = states[0][rows, pb].float()
                p_b.append(F.softmax(model.readout(h1).float(), -1)[rows, bb])
                cos_b.append(F.cosine_similarity(h1, W[bb], dim=-1))
        out[f"acc/{name}"] = torch.cat(acc).mean().item()
        if acc1:
            out[f"stage1/{name}"] = torch.cat(acc1).mean().item()
        if p_b:
            out[f"lens_p_bridge/{name}"] = torch.cat(p_b).mean().item()
            out[f"cos_bridge/{name}"] = torch.cat(cos_b).mean().item()
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, help="override the config (e.g. for a smoke test)")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    t = cfg["train"]
    if args.epochs is not None:
        t["epochs"] = args.epochs
    out_dir = os.path.join(args.out, cfg["name"], f"s{args.seed}")
    os.makedirs(out_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = ((lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device == "cuda"
           else contextlib.nullcontext)
    torch.manual_seed(args.seed)

    vocab, splits = make_dataset(**cfg["data"])          # the data seed is in the config
    pad = vocab.pad
    x, ans_pos, _, _ = to_tensors(splits["train"], pad, device)
    g = torch.Generator().manual_seed(0)
    eval_data = {}
    for name, ex in splits.items():
        if name == "train":
            continue
        if len(ex) > EVAL_MAX:
            ex = [ex[i] for i in torch.randperm(len(ex), generator=g)[:EVAL_MAX].tolist()]
        eval_data[name] = to_tensors(ex, pad, device)

    block_size = max(t.size(1) for t, *_ in [(x,), *eval_data.values()]) - 1
    mc = Config(vocab_size=vocab.size, block_size=block_size, **cfg["model"])
    model = LoopGPT(mc).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], betas=tuple(t["betas"]),
                            weight_decay=t["weight_decay"], fused=device == "cuda")
    n, bs = len(x), t["batch_size"]
    steps_per_epoch = math.ceil(n / bs)
    total = t["epochs"] * steps_per_epoch
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{cfg['name']} s{args.seed}: {n} train examples, {steps_per_epoch} steps/epoch, "
          f"{total} steps, {n_params / 1e6:.2f}M params, {device}", flush=True)

    log = open(os.path.join(out_dir, "metrics.jsonl"), "w")
    step, t0 = 0, time.time()
    for epoch in range(1, t["epochs"] + 1):
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(args.seed * 1_000_003 + epoch))
        for i in range(steps_per_epoch):
            idx = perm[i * bs:(i + 1) * bs].to(device)
            for group in opt.param_groups:
                group["lr"] = lr_at(step, total, t)
            loss = loss_fn(model, x[idx], ans_pos[idx], pad, t["loss"], amp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step()
            step += 1
        if epoch % cfg["eval_every"] == 0 or epoch == t["epochs"]:
            m = {"epoch": epoch, "step": step, "loss": loss.item(),
                 **evaluate(model, eval_data, pad, amp)}
            log.write(json.dumps(m) + "\n")
            log.flush()
            tests = " ".join(f"{k[4:]} {v:.3f}" for k, v in m.items() if k.startswith("acc/test"))
            print(f"ep {epoch} loss {m['loss']:.4f} {tests} ({time.time() - t0:.0f}s)", flush=True)
    torch.save({"model": model.state_dict(), "model_config": vars(mc), "config": cfg},
               os.path.join(out_dir, "final.pt"))


if __name__ == "__main__":
    main()
