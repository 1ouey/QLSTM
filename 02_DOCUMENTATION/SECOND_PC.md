# Instructions for Claude on the second PC (Windows, CPU only)

You are helping the user run part of the QLSTM experiments on their second computer. Read `CLAUDE.md` first; this file says what is different here.
The laptop runs the 4-qubit versions and does all the code, documents and `main` branch work. This PC only trains.

## Rules
- **Do not start any training until the user says "go" for that job.** Finish the setup, show the results, then wait.
- Do not change code, configs or documents. If something fails, show the full error and stop; do not work around it.
- Never use the test set (`evaluate_test` stays false). CPU only, no CUDA.
- **Never commit to or push `main`.** Results go to the branch `pc2-results`, only the folders listed below. The user agreed to this push once a job is finished.
- No co-author or Claude attribution line in commits. Never force-push.
- Run only the jobs listed here: the laptop runs `idea_n4_*`.

## 1. Setup (PowerShell)
Needed: Git and Python 3.14 (`winget install -e --id Git.Git`, `winget install -e --id Python.Python.3.14`, then reopen PowerShell).

    git clone https://github.com/1ouey/QLSTM          # already cloned: git switch main; git pull
    cd QLSTM\03_CODE
    py -3.14 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

If an exact version cannot be installed, stop and tell the user.

Dataset: copy the folder `UCI HAR Dataset` from the laptop into `QLSTM\` (next to `03_CODE`), or download it
(the archive contains a second zip, `UCI HAR Dataset.zip`, which holds the folder):

    $z = "$env:TEMP\har"
    Invoke-WebRequest "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip" -OutFile "$z.zip"
    Expand-Archive "$z.zip" $z
    Expand-Archive "$z\UCI HAR Dataset.zip" ..
    Test-Path "..\UCI HAR Dataset\train\X_train.txt"      # must print True

## 2. Checks
    $env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "1"      # again in every new PowerShell window
    foreach ($t in "basics","qlstm","qrnn","ideas") { .\.venv\Scripts\python.exe "tests\test_$t.py" }
    (Get-CimInstance Win32_Processor).NumberOfCores
    .\.venv\Scripts\python.exe scripts\run_grid.py --dir qlstm_ideas --pattern "idea_n6_*" --seeds 42 7 123 --dry-run

Expected: 40 lines starting with `ok`, no error, and `42 runs to do`. Use `--jobs` = number of physical cores, at most 6. Report this, then wait for "go".

## 3. Jobs, one after the other
Keep the PC plugged in and awake (`powercfg /change standby-timeout-ac 0`; pause Windows Update). Each finished run prints `ok`; report any `FAIL`.
If a job is interrupted, start the same command again: finished runs are skipped.

**Job 1: circuit ideas with 6 qubits, 42 runs**

    .\.venv\Scripts\python.exe scripts\run_grid.py --dir qlstm_ideas --pattern "idea_n6_*" --seeds 42 7 123 --jobs 4

Results in `results/runs_qlstm_ideas_n6`; `.\.venv\Scripts\python.exe scripts\compare_ideas.py` shows the table (the 4-qubit part is on the laptop).

**Job 2 (later, needs its own "go"): circuit of the original QLSTM paper, 5 runs**

    .\.venv\Scripts\python.exe scripts\run_grid.py --dir qlstm_ideas --pattern "chen_*" --jobs 4

Results in `results/runs_qlstm_chen`.

**Job 3 (later, needs its own "go"): QRNN ablation, 35 runs**

    .\.venv\Scripts\python.exe scripts\run_grid.py --dir qrnn_ablation --jobs 4

Results in `results/runs_qrnn_ablation`.

## 4. Send the results (after each finished job)
Check first that every run of the job has a `metrics.json`. Then, in `03_CODE`, with the results folder of that job:

    git switch -c pc2-results                             # later jobs: git switch pc2-results
    git add results/runs_qlstm_ideas_n6
    git status --short                                    # only files of that results folder may be listed as added
    git commit -m "Add 6-qubit circuit idea results (second PC)"
    git push -u origin pc2-results

If Git asks for a name and an email, or GitHub for a login, let the user do it. If the push fails, zip the folder for a USB stick instead.
