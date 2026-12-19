# Quantum LSTM (Project 16) — UCI HAR / IMDB

QLSTM whose four gates (input, forget, output, cell) are variational quantum circuits (PennyLane + PyTorch),
compared with classical LSTM / QRNN baselines. Group members: _(to fill)_.

## Setup
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt          # exact versions; torch CPU build, see file header
Dataset: unpack "UCI HAR Dataset" next to this folder (path set in `configs/*.yaml: data.root`).

## Run
    python scripts/run_experiment.py configs/har_lstm.yaml            # classical baseline
    python scripts/run_experiment.py configs/default.yaml --epochs 10 # QLSTM, 4 qubits
    python tests/test_basics.py                                       # sanity tests
Outputs go to `results/runs/<experiment>_s<seed>/` (metrics.json, history.csv, config.yaml).

## Layout
`src/data` loading + preprocessing (subject-grouped split; downsample 128->16, z-score, PCA->4, train-fit only) ·
`src/quantum` VQC circuit, QLSTM cell · `src/classical` baselines · `src/models` factory · `src/training` loop/metrics ·
`src/analysis` ablations, barren plateau, noise (planned) · `configs/` one YAML per experiment.

`evaluate_test: true` in a config enables the official test set; keep it false while developing.
