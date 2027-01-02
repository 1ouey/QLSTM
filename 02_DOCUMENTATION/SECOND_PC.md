# Instructions for Claude on the second PC (Windows, CPU only)

You are helping the user run part of the QLSTM experiments on their second computer. Read `CLAUDE.md` first; this file says what is different here.
The laptop runs its own part and does all the code, documents and `main` branch work. This PC only trains.

## Rules
- **Do not start any training until the user says "go" for that job.** Finish the setup, show the results, then wait.
- Do not change code, configs or documents. If something fails, show the full error and stop; do not work around it.
- Never use the test set (`evaluate_test` stays false). CPU only, no CUDA.
- **Never commit to or push `main`.** Results go to the branch `pc2-results`, only the folders listed below. The user agreed to this push once a job is finished.
- No co-author or Claude attribution line in commits. Never force-push.
- Run only the jobs listed here: the laptop does the rest.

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
    foreach ($t in "basics","qlstm","qrnn","ideas","swap") { .\.venv\Scripts\python.exe "tests\test_$t.py" }
    (Get-CimInstance Win32_Processor).NumberOfCores
    (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB

Expected: 45 lines starting with `ok` and no error. Use `--jobs` = number of physical cores, at most 6. The runs with 8 qubits and T=64 need roughly 2 GB
of memory each: with less than 16 GB in total, leave out the last pattern of Job 4 and tell the user. Report this; start only if the user has said "go" for the job.

## 3. Jobs, one after the other
Keep the PC plugged in and awake (`powercfg /change standby-timeout-ac 0`; pause Windows Update). Each finished run prints `ok`; report any `FAIL`.
If a job is interrupted, start the same command again: finished runs are skipped.

**Job 1: circuit ideas with 6 qubits, 42 runs.** Done and merged on 27 December.

**Job 2: RT + final rotation (RTF) with 6 qubits (T=16, 32) and 4 qubits (T=32, 64), 20 runs.** Done and merged on 28 December.

    .\.venv\Scripts\python.exe scripts\run_grid.py --dir qlstm_rtf --pattern "*_n[46]_*" --jobs 4

Results in `results/runs_qlstm_rtf` (the laptop runs `*_n8_*`, do not start those).

**Job 3: circuit of the original QLSTM paper, 5 runs.** Done and merged on 28 December.

    .\.venv\Scripts\python.exe scripts\run_grid.py --dir qlstm_ideas --pattern "chen_*" --jobs 4

Results in `results/runs_qlstm_chen`.

**Job 4 (current): new design (RTF without re-uploading, random start) at the 7 sizes not trained yet, 35 runs.** One command; the sizes run in this order:

    .\.venv\Scripts\python.exe scripts\run_grid.py --dir qlstm_sizes --pattern "*_T32_n6_*" "*_T16_n6_*" "*_T16_n8_*" "*_T32_n4_*" "*_T64_n4_*" "*_T64_n6_*" "*_T64_n8_*" --jobs 6

First run it with `--dry-run` added: it must print `35 runs to do`. Results in `results/runs_qlstm_sizes`. The last sizes may not finish in one night:
push what is finished when the user asks, and continue later with the same command. 4 qubits, T=16 exists already and the laptop runs 8 qubits, T=32: do not start those.

The QRNN ablation is on hold: do not run it.

**Job 5 (current): the 5 last development runs, then the last training of the final models.** After section 4 (get the new code), in this order, one after the other without waiting for the user:

    .\.venv\Scripts\python.exe tests\test_final.py
    .\.venv\Scripts\python.exe scripts\run_grid.py --dir qlstm_sizes --pattern "*_T64_n8_*" --jobs 5
    .\.venv\Scripts\python.exe scripts\make_final.py
    .\.venv\Scripts\python.exe scripts\final_train.py pc2 --jobs 6

The first command must print 3 lines `ok`. The third one fills in the number of epochs of `qlstm_T64_n8` in `configs/final/plan.json` (it must no longer be `None`); the share of the
computers does not change. The fourth must say `0 wait for their number of epochs`. Then push `results/runs_qlstm_sizes`, `results/final` and `configs/final/plan.json` to `pc2-results`.
Never run `scripts/final_test.py`: the test people are used once, on the laptop.

## 4. Get the new configs, send the results
Before a new job, in `03_CODE` (nothing to commit, the branch only moves forward):

    git fetch origin
    git switch pc2-results
    git merge --ff-only origin/main

After each finished job (or when the user asks for the finished part), check which runs have a `metrics.json`, then (example: Job 4):

    git add results/runs_qlstm_sizes
    git status --short                                    # only files of that results folder may be listed as added
    git commit -m "Add new design results at the other sizes (second PC)"
    git push origin pc2-results

If Git asks for a name and an email, or GitHub for a login, let the user do it. If the push fails, zip the folder for a USB stick instead.
