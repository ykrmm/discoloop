import random

import pytest
import torch

from data import build_graph, make_dataset
from model import Config, LoopGPT

SMALL = dict(entities=40, relations=8, out_degree=4, n_test=50, seed=0)


def walk(edges, head, rels):
    x = head
    for r in rels:
        x = edges[x][r]
    return x


@pytest.mark.parametrize("fmt", ["symbolic", "direct", "reverse"])
def test_splits(fmt):
    v, s = make_dataset(fmt=fmt, n_train={2: 200}, **SMALL)
    assert len(s["train_atoms"]) == 2 * 40 * 4
    assert len(s["train"]) == len(s["train_atoms"]) + 200
    train = {tuple(t) for t, *_ in s["train_chains"]}
    assert not train & {tuple(t) for t, *_ in s["test_id_2hop"]}
    E = v.E
    # G_B entities never appear in a training chain; test_ood chains only use G_B
    ents = lambda t: [x for x in t if x < 2 * E]  # noqa: E731
    assert all(max(ents(t)) < E for t, *_ in s["train_chains"])
    assert all(min(ents(t)) >= E for t, *_ in s["test_ood_2hop"])
    for name in ("train_chains", "test_id_2hop", "test_ood_2hop"):
        for t, bridge, pos, hops in s[name]:
            assert hops == 2 and t[-1] < 2 * E and bridge is not None
            if fmt == "reverse":
                assert t[pos] < 2 * E                     # the head
            else:
                assert 2 * E <= t[pos] < 2 * E + v.R      # r1


def test_answers_follow_the_graph():
    rng = random.Random(0)
    g_a = build_graph(list(range(40)), 8, 4, rng)
    g_b = build_graph(list(range(40, 80)), 8, 4, rng)
    edges = {**g_a, **g_b}
    v, s = make_dataset(fmt="symbolic", n_train={2: 100, 3: 100}, **SMALL)
    for name in ("train_chains", "test_id_3hop", "test_ood_3hop", "test_ood_2hop"):
        for t, bridge, _, hops in s[name]:
            head, rels = t[0], [x - 2 * 40 for x in t[1:-1]]
            assert walk(edges, head, rels) == t[-1]
            assert edges[head][rels[0]] == bridge


def test_reentry_and_skip_answer():
    torch.manual_seed(0)
    c = Config(vocab_size=30, block_size=6, n_layer=2, n_loops=2, n_head=2, n_embd=16, disco=True)
    m = LoopGPT(c)
    x = torch.randint(0, 30, (3, 6))
    ans = torch.tensor([5, 3, 4])
    h = torch.randn(3, 6, 16)
    m.c.skip_answer = True
    out = m.reentry(h, ans)
    rows = torch.arange(3)
    assert torch.equal(out[rows, ans], h[rows, ans])     # no re-entry at the answer position
    assert not torch.equal(out[0, 0], h[0, 0])
    # one loop = no re-entry: stage-1 logits do not depend on the DiscoLoop switch
    m2 = LoopGPT(Config(**{**vars(c), "disco": False}))
    m2.load_state_dict({k: v for k, v in m.state_dict().items() if not k.startswith("disco")})
    assert torch.allclose(m(x, ans, n_loops=1)[0], m2(x, ans, n_loops=1)[0])
    assert not torch.allclose(m(x, ans)[0], m2(x, ans)[0])


def test_learned_gate_adds_d_plus_one_params():
    base = Config(vocab_size=30, block_size=6, n_layer=2, n_head=2, n_embd=16, disco=True)
    n = lambda c: sum(p.numel() for p in LoopGPT(c).parameters())  # noqa: E731
    assert n(Config(**{**vars(base), "gate": "learned"})) - n(base) == 16 + 1


def test_skip_answer_requires_answer_pos():
    m = LoopGPT(Config(vocab_size=30, block_size=6, n_layer=1, n_head=2, n_embd=16, disco=True,
                       skip_answer=True))
    with pytest.raises(ValueError):
        m(torch.randint(0, 30, (2, 6)))
