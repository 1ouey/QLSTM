# Job for a cloud computer: QRNN with 64 time steps (15 runs)
You only download this repository: no login, no commit, no push, no pull request. The results go to the user as a zip file, nowhere else.
Do not change the code, the configs or the seeds. If something fails, show the full error and stop. Other jobs in this repository are done by other computers.

1. Download and unpack `https://github.com/1ouey/QLSTM/archive/refs/heads/main.zip` (or `git clone https://github.com/1ouey/QLSTM`).
2. Data, in the main folder of the project (the archive contains a second zip with the folder `UCI HAR Dataset`):

       curl -L -o har.zip "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
       unzip -q har.zip -d har && unzip -q "har/UCI HAR Dataset.zip" -d .
       ls "UCI HAR Dataset/train/Inertial Signals"          # 9 files

3. Python 3.14 if possible, in a virtual environment. In `03_CODE`: `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`,
   then `pip install -r requirements.txt`. If an exact version cannot be installed, tell the user before starting. CPU only.
4. `python tests/test_qrnn.py` must print 9 lines starting with `ok`.
5. `python scripts/remote_job.py check` must print `CHECK OK` (a few seconds). Otherwise stop and report.
6. Part 1, as a background task with its output saved to a file: `python scripts/remote_job.py 4` (4 qubits, 5 runs, 4 at once).
7. After **every** finished run, `results.zip` in the main folder is written again. Give it to the user each time: the machine can be reset.
8. Part 2, when part 1 is finished and its zip delivered: `python scripts/remote_job.py 6` (6 qubits, 5 runs).
9. After a reset: unpack the last `results.zip` inside `03_CODE` and start the same command again. Finished runs are skipped.
10. Part 3: `python scripts/remote_job.py 8` (8 qubits, 5 runs).

All three parts were finished on 28 December, checked and added to `03_CODE/results/runs_qrnn`.

## Final job: last training of the final models (44 runs)
Same rules: only download, never push, change nothing. The rules and the list of runs are in `03_CODE/configs/final/plan.json`.
1. Download `main.zip` again (the code is new). Keep the folder `UCI HAR Dataset` in the main folder. Only its `train` part is used.
2. In `03_CODE`: `python tests/test_final.py` must print 3 lines starting with `ok` (about 1 minute). Otherwise stop and report.
3. As a background task with its output saved to a file: `python scripts/final_train.py duet` (4 runs at once, about 7 to 9 hours).
4. After every finished run, `final.zip` in the main folder is written again: give it to the user regularly, at least every hour. The machine can be reset.
5. After a reset: unpack the last `final.zip` inside `03_CODE` and start the same command again. Finished runs are skipped.

### Last 10 runs (29 December)
The 44 runs are done and in the repository. 10 more were added to the share `duet` in `plan.json`. Same 5 steps with a fresh `main.zip` in a new folder: the script must say `10 runs to do`.
About 2 to 3 hours. `final.zip` then also contains the runs that were already finished.
