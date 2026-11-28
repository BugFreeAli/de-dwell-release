# de-dwell

Dwell-based directed-energy scheduling against a set of incoming threats: an exact model, an exact dynamic programme, index and certainty-equivalent planners, rollout improvements, learned scorers, and the experiments that compare them for two objectives (expected killed value and the probability that the killed value reaches a required level).

## Requirements

Python 3.12, numpy, pandas, matplotlib (figure scripts only) and pytest. Tested with Python 3.12.16, numpy 2.5.4 and pandas 3.0.6 on Windows 11.

    pip install -r requirements.txt

## Layout

    src/dwell/      model, exact dynamic programme, planners, learners, analysis logic
    scripts/        run, analyse, gate and mutation scripts, one set per experiment
    tests/          unit tests (exact dynamic programme against an independent brute force, planners, analysis rules, run layouts)
    configs/        run configurations (grids, seeds, instance counts)

## Tests

    python -m pytest -q tests

## Running an experiment

Run configurations are in `configs/aNN_*.json`. From A11 on, each experiment has `run_aNN.py`, `analyze_aNN.py`, `aNN_gate.py` and `mutate_aNN.py`. Raw per-instance outputs are not stored in the repository; they are regenerated from a configuration and its seed.

Example (experiment A20, robustness of the scale-learning planner):

    python scripts/mutate_a20.py
    python scripts/run_a20.py --config configs/a20_audit.json --workers 4
    python scripts/a20_gate.py
    python scripts/run_a20.py --config configs/a20_main.json --workers 4
    python scripts/analyze_a20.py --dir results/a20_main

A main run starts only if `results/a20_gate.json` carries the hash of the current code; `a20_gate.py` writes it after the tests, the mutation check and the audit run pass. Runs are resumable: a finished cell file is skipped.

## Experiments

| Experiment | Topic |
|---|---|
| A13 | geometry-dependent slew |
| A14 | survival-probability objective against the exact expected-value optimum |
| A15 | learned scorers against objective-aware planners |
| A16 | confirmatory evaluation of the survival-aware planner |
| A17 | planner robustness across instance families |
| A18 | wrong dwell scale |
| A19 | planner that learns the dwell scale during the episode |
| A20 | robustness of the scale-learning planner |

`docs/burley_tables_transcribed.csv` holds the relative dwell-error figures used by `scripts/burley_stats.py`.
