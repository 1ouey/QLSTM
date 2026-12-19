# Quantum LSTM (Project 16) — UCI HAR / IMDB

QLSTM whose four gates (input, forget, output, cell) are variational quantum circuits (PennyLane + PyTorch),
compared with classical LSTM / QRNN baselines. Group members: _(to fill)_.

## Setup
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt          # exact versions; torch CPU build, see file header
Dataset: unpack "UCI HAR Dataset" next to this folder (path set in `configs/*.yaml: data.root`).

## Run
    python scripts/make_grid.py                 # writes configs/grid/ (majority + LSTM T{16,32,64} x hidden{4,6,8,16})
    python scripts/run_grid.py --dry-run        # list pending runs (3 seeds each, max 4 processes, 1 thread each)
    python scripts/run_grid.py --pattern 'lstm_T16_h4'
    python -m src.analysis.aggregate            # mean +- std table over seeds -> results/summary_val.csv
    python scripts/run_experiment.py configs/default.yaml --epochs 10   # single run (QLSTM smoke config)
    python tests/test_basics.py                 # sanity tests (synthetic data + HAR split checks)
Outputs go to `results/runs/<experiment>_s<seed>/` (metrics.json, history.csv, config.yaml).
Runs use 1 CPU thread and deterministic torch settings (recorded in metrics.json).

## Layout
`src/data` loading + preprocessing (subject-grouped split; downsample 128->16, z-score, PCA->4, train-fit only) ·
`src/quantum` VQC circuit, QLSTM cell · `src/classical` baselines · `src/models` factory · `src/training` loop/metrics ·
`src/analysis` ablations, barren plateau, noise (planned) · `configs/` one YAML per experiment.

`evaluate_test: true` in a config enables the official test set; keep it false while developing.
