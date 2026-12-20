# Quantum LSTM (Project 16): QLSTM vs classical LSTM on UCI HAR

Master 2 Quantum Machine Learning project (Ferhat Abbas University, Setif 1). A QLSTM whose four gates are variational quantum
circuits (PennyLane + PyTorch), compared with a classical LSTM, a QRNN and a majority baseline on UCI HAR with subject-independent evaluation.

**Status (2026-12-20):** data pipeline, classical LSTM baseline and experiment tooling are done; the QLSTM is implemented but not yet trained.
Frozen baseline (validation, 4 PCA features, 16 time steps, 5 seeds): LSTM hidden 4 (190 params) 88.9 +- 1.4% accuracy, hidden 16 93.7 +- 0.9%, majority class 18.4%.

- What was done and every result: [`02_DOCUMENTATION/PROJECT_LOG.md`](02_DOCUMENTATION/PROJECT_LOG.md)
- Plan, ablation grids, open decisions, deliverables: [`02_DOCUMENTATION/ROADMAP.md`](02_DOCUMENTATION/ROADMAP.md)
- Code, setup and how to run: [`03_CODE/README.md`](03_CODE/README.md)

The dataset (`UCI HAR Dataset/`) is not in the repository; see `05_DATASETS/dataset_links.md`.
Folder layout follows the course handout (`01_REPORT` ... `07_EXTRA`).
