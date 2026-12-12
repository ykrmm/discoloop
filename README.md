# DiscoLoop, minimal reproduction

A small, single-file-per-concept reproduction of the synthetic experiments of
**DiscoLoop** (Fu et al., 2026, [arXiv:2607.00341](https://arxiv.org/abs/2607.00341)):
can a looped transformer compose two facts it has only seen separately, for entities that never
appeared in any composed example?

The code covers the paper's three synthetic settings, plus the skip-answer variant that
Zhang & Chen (2026, [arXiv:2611.21921](https://arxiv.org/abs/2611.21921), App. A.4) use to
diagnose why DiscoLoop fails under their recipe:

| | Configs |
|---|---|
| Symbolic 2-hop (Sec. 3.1, 5.1) | `configs/symbolic/` |
| Synthetic language, direct and reverse questions (Sec. 5.2) | `configs/nl_direct/`, `configs/nl_reverse/` |
| Symbolic 3-hop (App. A.2) | `configs/threehop/` |

Each folder compares an untied baseline (`noloop`), a vanilla looped transformer (`loop`), and
DiscoLoop variants (`disco*`).

## Task

Two knowledge graphs, G_A and G_B, with no entities in common, share 50 relations; each has
500 entities with 10 outgoing edges each.

- **Training data:** every atomic fact of both graphs, plus 2-hop questions about G_A only.
- **`test_id`:** held-out 2-hop questions about G_A.
- **`test_ood`:** 2-hop questions about G_B. G_B's entities were seen only in single facts,
  never in a composed question.

The logged split names are `train_atoms`, `train_chains`, `test_id_2hop` and `test_ood_2hop`
(plus `test_id_3hop` and `test_ood_3hop` for the 3-hop task). The dataset is fixed by `data.seed`
in each config, so every training seed sees the same splits.

Formats (one token per entity and relation; the model predicts the last token):

```
symbolic   a r b                     a r1 r2 c
direct     a 's r is b               a 's r1 's r2 is c
reverse    a 's r is b               who is the r2 of the r1 of a ? answer: c
```

The paper does not say how its language task is tokenized. We use one token per name and
relation (word-level), so the decode `Phi` can recover the bridge as a single token.

## Models

`model.py` is a pre-LN GPT block stack applied `n_loops` times, with tied embeddings and learned
absolute positions. DiscoLoop adds a soft decode-then-encode re-entry between loops (Eq. 4–6):

```
H <- H + alpha * RMSNorm(Phi(H)),   Phi(h) = softmax(W ln_f(h) / tau) W
```

The paper writes `W h`. Here the LM head is read through the final LayerNorm, as it is
everywhere else in the model (and in Hugging Face models). The RMSNorm has a learnable gain;
the paper does not say whether it does.

- `alpha` is either fixed (`gate: fixed`) or a learned token-wise gate (`gate: learned`, Eq. 6).
- `skip_answer: true` leaves out the re-entry at the position that predicts the answer.
  Zhang & Chen (App. A.4) found that, otherwise, loop 2 can copy the answer that loop 1 decoded
  there.

**Training recipe.** The DiscoLoop paper does not report the base model or optimizer for its
synthetic runs, so we use the fully specified recipe of Zhang & Chen (App. A.1–A.2):
- model: width 256, 4 heads, MLP 1024, blocks of 4 layers;
- optimizer: AdamW, lr 1e-3, betas (0.9, 0.98), weight decay 0.1 on all parameters;
- schedule: 1000 warmup steps, then cosine decay to 0.1 × lr; gradient clipping 1.0;
- batch size 512; loss on the answer token only;
- 3000 epochs (120k steps) for the symbolic task, 5000 for the language and 3-hop tasks, as in
  the DiscoLoop paper.

## Usage

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
uv sync
uv run pytest -q                                              # data and model checks
uv run python train.py configs/symbolic/disco_skip.yaml --seed 0
uv run python train.py configs/symbolic/loop.yaml --epochs 5  # quick smoke test
uv run python summarize.py                                    # table of all runs in runs/
```

Each run writes `runs/<name>/s<seed>/metrics.jsonl`, one line per evaluation:
- `acc/<split>`: final accuracy on each split;
- `stage1/<split>`: accuracy when the answer is read after loop 1;
- `lens_p_bridge/<split>`, `cos_bridge/<split>`: the probability of the bridge entity, and its
  cosine with the state after loop 1, at the position where the bridge becomes computable
  (Table 1b). These are only meaningful with `loss: answer`: with `loss: all`, that position
  is trained to predict the next word.

Training and test splits are evaluated on at most 2000 examples each. `--seed` (the `s<seed>`
folder) sets the initial weights and the batch order only.

It also writes `final.pt`. A symbolic run (3000 epochs, 120k steps) takes about 25 minutes on
an H100; the 5000-epoch configs take about 5/3 as long.

## Running all experiments

The models are small (3.4M parameters looped, 6.6M untied), so many runs fit on one GPU at once.
Two scripts in `scripts/` launch the whole sweep (every config × seeds). Run them from the repo
root, after `uv sync`.

### On your own machine: `scripts/run_all.sh`

```bash
bash scripts/run_all.sh                                       # every config, seeds 0 and 1
bash scripts/run_all.sh configs/symbolic/*.yaml               # only these configs
SEEDS="0 1 2" PARALLEL=4 bash scripts/run_all.sh              # 3 seeds, 4 runs at a time
EPOCHS=1 SEEDS=0 bash scripts/run_all.sh configs/symbolic/loop.yaml   # smoke test (seconds)
```

| Variable | Default | Meaning |
|---|---|---|
| `SEEDS` | `"0 1"` | training seeds, space-separated |
| `PARALLEL` | `8` | runs at once; lower it if the GPU runs out of memory |
| `EPOCHS` | (config) | override every config's epochs; results go to `runs/smoke/` |

Each run logs to `logs/<name>_s<seed>.log`, and the script prints the `summarize.py` table at
the end. Runs that already have a `final.pt` are skipped, so if the sweep is interrupted, run
the same command again to resume it (an unfinished run restarts from scratch). The script
exits with an error if any run failed.

### On a SLURM cluster: `scripts/slurm.sh`

`scripts/slurm.sh` submits the same sweep as one job on one GPU.

1. Edit its `#SBATCH` lines for your cluster: time limit, memory, and, if your cluster needs
   them, `--partition`, `--account` and `--qos` (uncomment those lines; `sinfo` lists the
   partitions).
2. On the login node, install the environment: `uv sync`.
3. Submit from the repo root:

   ```bash
   sbatch scripts/slurm.sh                                    # every config, seeds 0 and 1
   sbatch scripts/slurm.sh configs/symbolic/*.yaml            # only these configs
   sbatch --export=ALL,SEEDS="0 1 2",PARALLEL=8 scripts/slurm.sh
   ```

4. Follow it with `squeue --me` and `tail -f results/slurm_discoloop_<jobid>.out`. If the job
   hits its time limit, submit the same command again: finished runs are skipped.

To use a different CUDA build of PyTorch, change the `torch` requirement in `pyproject.toml`
(see the [uv PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/)).

## Reference numbers (two-hop, final ID / OOD accuracy)

| Model | DiscoLoop paper | Zhang & Chen recipe | This repo |
|---|---|---|---|
| no loop (8 untied layers) | < 0.20 / ~0 | 0.20 / 0.00 | |
| vanilla loop 4 × 2 | 0.71 / 0.08 | 0.78 / 0.00 | |
| DiscoLoop (re-entry everywhere) | ~1.0 / ~1.0 | 0.11 / 0.00 | |
| DiscoLoop, no re-entry at the answer | – | 1.00 / 0.97–1.00 | |

DiscoLoop paper, other settings:
- **Language tasks (learned gate):** about 1.0 ID and 0.95 OOD for both question formats
  (Sec. 5.2). The vanilla loop reaches about 0.9 ID but fails OOD, especially with reverse
  questions.
- **3-hop:** about 1.0 ID and 0.65 OOD for DiscoLoop; the baselines stay near 0 OOD
  (App. A.2).

## Files

```
data.py       graphs, splits and the three formats
model.py      looped GPT + DiscoLoop re-entry
train.py      training and evaluation (one run)
summarize.py  results table
configs/      one YAML per experiment
scripts/      launchers: run_all.sh (any machine), slurm.sh (SLURM template)
tests/        data and model checks
```

## References

- H. Fu, T. Guo, Z. Wang, H. Zhu, J. D. Lee, J. Jiao, S. Russell, S. Mei. *DiscoLoop: Looping
  Discrete Embeddings and Continuous Hidden States for Multi-hop Reasoning.* arXiv:2607.00341, 2026.
- Zhang & Chen. *Latent Fact Composition under Next-Token Training.* arXiv:2611.21921, 2026.
- B. Wang, X. Yue, Y. Su, H. Sun. *Grokked Transformers are Implicit Reasoners.* NeurIPS 2024
  (the two-graph protocol).
