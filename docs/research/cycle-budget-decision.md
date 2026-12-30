# Cycle count quality and budget rule

Issue [#903](https://github.com/Adit-Jain-srm/NightmareNet/issues/903) keeps the
general default at **3 cycles** until a live study supports changing it.
Calibrated curves in `results/convergence/` cannot establish runtime cost.

## Selection rule

Use the DistilBERT SST-2 validation split, with seed 42 and the same training
and validation examples for every cycle. Quality is mean distorted accuracy
over Dream and Nightmare at strengths 0.3, 0.5 and 0.7, on a 0–1 scale. Record
clean accuracy separately. Measure wall seconds for each training cycle and
its held-out evaluations, synchronizing CUDA when used. Model and dataset
loading are excluded.

Choose the earliest measured cycle within 0.005 absolute accuracy of the
best observed robustness, provided its cumulative time is at most 1.25 times
the measured cumulative time at cycle 3. Require at least four consecutive
cycles. If no prefix qualifies or evidence is missing, retain 3. This rule
proposes a ceiling for the studied setting. A general default change requires
review of live evidence across supported settings. Explicit `training.num_cycles`
overrides continue to take precedence through normal config merging.
The decision tool requires seed 42 and positive actual training and validation
sample counts in the live artifact.

## Run and reproduce

```bash
python scripts/convergence_analysis.py --run --device cpu --config configs/examples/cycle-budget-study.yaml --models distilbert-base-uncased --out-dir results/cycle_budget/live
python scripts/cycle_budget.py results/cycle_budget/live/distilbert-base-uncased.json --output results/cycle_budget/decision.json
```

Use `--device cuda` for a GPU run. The study uses a Wake and Nightmare
training pass per cycle, as in the existing convergence benchmark. It is a
comparison of that workload, not a measurement of the full production cycle.
Record hardware and the generated artifacts alongside any published decision.

## Evidence status

| Backbone | Cycles | Held-out quality | Wall time | Decision |
| --- | ---: | --- | --- | --- |
| DistilBERT | 3 | Live measurement pending | Live measurement pending | Retain default |

The decision script prints per-cycle quality, clean accuracy and cumulative
seconds from a live artifact. It rejects calibrated or incomplete records.
