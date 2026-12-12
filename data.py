"""Two-graph multi-hop dataset of DiscoLoop (Fu et al. 2026, Sec. 2, 3.1, 5.2 and App. A.2).

Two entity-disjoint knowledge graphs share one relation vocabulary. Every entity has exactly
`out_degree` outgoing edges with distinct relations; tails are drawn uniformly from the same
graph (no self-loops), so every chain has a unique answer.

  train     all atomic facts of both graphs + k-hop questions sampled from G_A
  test_id   further k-hop questions of G_A (disjoint from train)
  test_ood  k-hop questions of G_B: G_B was only ever seen as atomic facts

Formats (`fmt`):
  symbolic   a r b                     a r1 r2 c
  direct     a 's r is b               a 's r1 's r2 is c
  reverse    a 's r is b               who is the r2 of the r1 of a ? answer: c

Natural-language formats are word-level: every entity and relation is one token, as the
symbolic ones, plus a few function words.

Token ids: G_A entities 0..E-1, G_B entities E..2E-1, relations 2E..2E+R-1, PAD = 2E+R,
then the function words.
"""

import random

FUNCTION_WORDS = ["'s", "is", "who", "the", "of", "?", "answer:"]


def build_graph(entities, n_rel, out_degree, rng):
    """{head: {relation: tail}}."""
    edges = {}
    for a in entities:
        others = [e for e in entities if e != a]
        edges[a] = {r: rng.choice(others) for r in rng.sample(range(n_rel), out_degree)}
    return edges


def all_two_hop(edges):
    """Every 2-hop chain as (head, (r1, r2), answer, bridge)."""
    return [(a, (r1, r2), edges[b][r2], b)
            for a in edges for r1, b in edges[a].items() for r2 in edges[b]]


def sample_k_hop(edges, k, n, rng):
    """n distinct k-hop chains (head, relations, answer, first bridge), sampled uniformly by
    walking k random edges from a random head."""
    degree = len(next(iter(edges.values())))
    assert n <= len(edges) * degree ** k, "more chains requested than exist"
    heads, seen, out = list(edges), set(), []
    while len(out) < n:
        a = rng.choice(heads)
        x, rels, bridge = a, [], None
        for i in range(k):
            r = rng.choice(list(edges[x]))
            rels.append(r)
            x = edges[x][r]
            if i == 0:
                bridge = x
        key = (a, tuple(rels))
        if key not in seen:
            seen.add(key)
            out.append((a, tuple(rels), x, bridge))
    return out


class Vocab:
    def __init__(self, n_ent_per_graph, n_rel, fmt):
        self.E, self.R = n_ent_per_graph, n_rel
        self.pad = 2 * self.E + self.R
        words = FUNCTION_WORDS if fmt != "symbolic" else []
        self.word = {w: self.pad + 1 + i for i, w in enumerate(words)}
        self.size = self.pad + 1 + len(words)

    def rel(self, r):
        return 2 * self.E + r


def render(v, fmt, head, rels, answer):
    """Token ids of one example; the answer is always the last token.
    Returns (tokens, bridge_pos): bridge_pos is the input position where the first bridge
    becomes computable (both the head and r1 have been read)."""
    w, r = v.word, [v.rel(x) for x in rels]
    if fmt == "symbolic":
        return [head, *r, answer], 1
    if fmt == "direct" or len(rels) == 1:            # atomic facts are the same in both NL formats
        toks = [head]
        for x in r:
            toks += [w["'s"], x]
        return toks + [w["is"], answer], 2
    if fmt == "reverse":
        toks = [w["who"], w["is"]]
        for x in reversed(r):
            toks += [w["the"], x, w["of"]]
        toks += [head, w["?"], w["answer:"], answer]
        return toks, len(toks) - 4                   # position of the head
    raise ValueError(f"unknown format {fmt!r}")


def make_dataset(fmt="symbolic", entities=500, relations=50, out_degree=10,
                 n_train={2: 10000}, n_test=2000, seed=0):
    """Returns (vocab, splits). splits[name] is a list of (tokens, bridge, bridge_pos, hops);
    bridge is None for atomic facts. Test splits are named test_id_{k}hop / test_ood_{k}hop."""
    n_train = {int(k): n for k, n in n_train.items()}
    rng = random.Random(seed)
    E = entities
    g_a = build_graph(list(range(E)), relations, out_degree, rng)
    g_b = build_graph(list(range(E, 2 * E)), relations, out_degree, rng)
    v = Vocab(E, relations, fmt)

    def ex(chain):
        head, rels, answer, bridge = chain
        toks, pos = render(v, fmt, head, rels, answer)
        return toks, (bridge if len(rels) > 1 else None), pos, len(rels)

    atoms = [(h, (r,), t, None) for g in (g_a, g_b) for h in g for r, t in g[h].items()]
    splits = {"train": [ex(c) for c in atoms], "train_atoms": [ex(c) for c in atoms]}
    splits["train_chains"] = []
    for k in sorted(n_train):
        if k == 2:   # enumerate all 2-hop chains and shuffle
            ch_a, ch_b = all_two_hop(g_a), all_two_hop(g_b)
            assert len(ch_a) >= n_train[k] + n_test and len(ch_b) >= n_test, "graph too small"
            rng.shuffle(ch_a)
            rng.shuffle(ch_b)
            train, test_id, test_ood = (ch_a[:n_train[k]], ch_a[n_train[k]:n_train[k] + n_test],
                                        ch_b[:n_test])
        else:
            chains = sample_k_hop(g_a, k, n_train[k] + n_test, rng)
            train, test_id = chains[:n_train[k]], chains[n_train[k]:]
            test_ood = sample_k_hop(g_b, k, n_test, rng)
        splits["train"] += [ex(c) for c in train]
        splits["train_chains"] += [ex(c) for c in train]
        splits[f"test_id_{k}hop"] = [ex(c) for c in test_id]
        splits[f"test_ood_{k}hop"] = [ex(c) for c in test_ood]
    return v, splits
