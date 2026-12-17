"""Queue for the held-out (unseen) corruption validation: 14 (model, seed) pairs, one GPU job at a time.

Runs the advisor's src/eval_unseen_corruptions_v2.py (unchanged) with the settings of the finished, verified
mobilenet_v3_large seed 42 run: batch size 16, num_workers 0. Validation split only; the test set is never read.

Crash safety (project rules):
  - each pair is written to results/phase3_v2/unseen_validation/.tmp_<model>_seed<n>/<model>_seed<n>/ (via the
    script's --output-root) and moved in one step to unseen_validation/<model>_seed<n>/ only after the script exited
    with 0 and wrote heldout_summary.csv and heldout_eval_manifest.json (the manifest is written last);
  - a pair whose final folder holds both files is complete and is skipped, never rerun or overwritten;
  - a leftover .tmp_ folder is a half-done pair: it is reported in queue.log, deleted (only that folder) and the pair
    restarts from the beginning;
  - a final folder without both files stops the queue (needs the user).
The machine is kept awake by this process only (SetThreadExecutionState); no power setting is changed.
Progress goes to results/phase3_v2/queue_logs/queue.log, unseen_state.json and docs/HANDOVER.md; at the end the
queue writes "BİTTİ" and collects every heldout_summary.csv into one new table.

Usage: py -3.11 src/run_unseen_queue.py [--dry-run]
"""
import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime

import numpy as np

if not hasattr(np, "float_"):
    np.float_ = np.float64
if not hasattr(np, "int_"):
    np.int_ = np.int64

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(BASE, "results", "phase3_v2")
ROOT = os.path.join(V2, "unseen_validation")
LOGS = os.path.join(V2, "queue_logs")
QUEUE_LOG = os.path.join(LOGS, "queue.log")
STATE = os.path.join(LOGS, "unseen_state.json")
HANDOVER = os.path.join(BASE, "docs", "HANDOVER.md")
SCRIPT = os.path.join(BASE, "src", "eval_unseen_corruptions_v2.py")
BATCH_SIZE, NUM_WORKERS = 16, 0  # as in unseen_validation/mobilenet_v3_large_seed42/heldout_eval_manifest.json
TIMEOUT_SEC = 6 * 3600
JOBS = ([("resnet18", s) for s in range(42, 47)] + [("mobilenet_v3_large", s) for s in range(43, 47)]
        + [("convnext_tiny", s) for s in range(42, 47)])
REFERENCE = ("mobilenet_v3_large", 42)
DONE_FILES = ("heldout_summary.csv", "heldout_eval_manifest.json")


def log(msg):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(QUEUE_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def save_state(**kw):
    state = {}
    if os.path.exists(STATE):
        with open(STATE, encoding="utf-8") as f:
            state = json.load(f)
    state.update(kw, updated_at=datetime.now().isoformat(timespec="seconds"))
    with open(STATE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


def name(model, seed):
    return f"{model}_seed{seed}"


def is_done(model, seed):
    d = os.path.join(ROOT, name(model, seed))
    return all(os.path.isfile(os.path.join(d, f)) for f in DONE_FILES)


def keep_awake():
    if os.name == "nt":  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED, released when the process ends
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000002)


def summary_text(model, seed):
    import pandas as pd
    s = pd.read_csv(os.path.join(ROOT, name(model, seed), "heldout_summary.csv"))
    return ", ".join(f"{r.Strategy} acc {r.Mean_HeldOut_Acc:.2f} / F1 {r.Mean_HeldOut_Macro_F1:.2f}"
                     for r in s.itertuples())


def collect():
    import pandas as pd
    frames = [pd.read_csv(os.path.join(ROOT, name(m, s), "heldout_summary.csv"))
              for m, s in [REFERENCE] + JOBS if is_done(m, s)]
    table = pd.concat(frames, ignore_index=True).sort_values(["Model", "Strategy", "Seed"])
    out = os.path.join(ROOT, "heldout_summary_all_pairs.csv")
    if os.path.exists(out):
        out = os.path.join(ROOT, f"heldout_summary_all_pairs_{datetime.now():%Y%m%d_%H%M%S}.csv")
    table.to_csv(out, index=False)
    return out, len(frames)


def stop(msg):
    log("DURDU: " + msg)
    save_state(status="stopped", reason=msg, current_job=None, child_pid=None)
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if os.path.exists(STATE) and not args.dry_run:
        with open(STATE, encoding="utf-8") as f:
            old = json.load(f)
        if old.get("status") == "running" and old.get("pid"):
            r = subprocess.run(["tasklist", "/FI", f"PID eq {old['pid']}"], capture_output=True, text=True)
            if str(old["pid"]) in r.stdout:
                sys.exit(f"[ABORT] the unseen queue is already running (PID {old['pid']})")

    if not is_done(*REFERENCE):
        sys.exit("[ABORT] reference run mobilenet_v3_large_seed42 is missing")
    with open(os.path.join(ROOT, name(*REFERENCE), "heldout_eval_manifest.json"), encoding="utf-8") as f:
        ref = json.load(f)
    if (ref["evaluation_batch_size"], ref["evaluation_workers"]) != (BATCH_SIZE, NUM_WORKERS):
        sys.exit("[ABORT] reference settings differ from this queue's settings")

    leftovers = sorted(n for n in os.listdir(ROOT) if n.startswith(".tmp_"))
    plan = []
    for m, s in JOBS:
        d = os.path.join(ROOT, name(m, s))
        if is_done(m, s):
            plan.append(("atla (tamam)", m, s))
        elif os.path.exists(d):
            plan.append(("YARIM SON KLASOR", m, s))
        else:
            plan.append(("calisir", m, s))
    if args.dry_run:
        for st, m, s in plan:
            print(f"  {st:14s} {name(m, s)}")
        print("  yarim .tmp_ klasorleri:", leftovers or "yok")
        return
    bad = [name(m, s) for st, m, s in plan if st == "YARIM SON KLASOR"]
    if bad:
        stop(f"unseen: metrics dosyasi olmayan son klasor(ler): {bad}; kullaniciya soruluyor, hicbir sey silinmedi")

    keep_awake()
    save_state(status="running", pid=os.getpid(), started_at=datetime.now().isoformat(timespec="seconds"),
               current_job=None, child_pid=None, reason=None)
    todo = [(m, s) for st, m, s in plan if st == "calisir"]
    log(f"BASLADI unseen kuyrugu: {len(todo)} cift calisacak, {14 - len(todo)} tamam; batch {BATCH_SIZE}, "
        f"num_workers {NUM_WORKERS}; keep-awake acik (SetThreadExecutionState, PID {os.getpid()})")
    for n in leftovers:
        shutil.rmtree(os.path.join(ROOT, n))
        log(f"YARIM unseen klasoru bulundu ve silindi: unseen_validation/{n} (cift bastan calisacak)")

    for m, s in todo:
        tmp_root = os.path.join(ROOT, f".tmp_{name(m, s)}")
        log_path = os.path.join(LOGS, f"unseen_{name(m, s)}.log")
        cmd = [sys.executable, "-X", "utf8", SCRIPT, "--model", m, "--seed", str(s), "--output-root", tmp_root,
               "--batch-size", str(BATCH_SIZE), "--num-workers", str(NUM_WORKERS)]
        log(f"BASLADI unseen {name(m, s)}")
        t0 = time.time()
        with open(log_path, "w", encoding="utf-8") as lf:
            p = subprocess.Popen(cmd, cwd=BASE, stdout=lf, stderr=subprocess.STDOUT)
            save_state(current_job=name(m, s), child_pid=p.pid)
            try:
                rc = p.wait(timeout=TIMEOUT_SEC)
            except subprocess.TimeoutExpired:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
                rc = "timeout"
        out = os.path.join(tmp_root, name(m, s))
        if rc != 0 or not all(os.path.isfile(os.path.join(out, f)) for f in DONE_FILES):
            with open(log_path, encoding="utf-8", errors="replace") as lf:
                tail = " | ".join(x.strip() for x in lf.read().splitlines()[-3:])
            if os.path.isdir(tmp_root):
                shutil.rmtree(tmp_root)
            stop(f"unseen {name(m, s)} hata (cikis {rc}); yarim .tmp_ klasoru silindi; son satirlar: {tail[:400]}")
        os.rename(out, os.path.join(ROOT, name(m, s)))
        os.rmdir(tmp_root)
        minutes = (time.time() - t0) / 60
        text = summary_text(m, s)
        log(f"TAMAM unseen {name(m, s)}: {minutes:.1f} dk; {text}")
        with open(HANDOVER, "a", encoding="utf-8") as f:
            f.write(f"- {datetime.now():%Y-%m-%d %H:%M}: unseen (held-out) validation {name(m, s)} tamam, "
                    f"{minutes:.1f} dk (batch {BATCH_SIZE}, num_workers {NUM_WORKERS}). Ortalama held-out: {text}. "
                    f"results/phase3_v2/unseen_validation/{name(m, s)}/\n")
        save_state(current_job=None, child_pid=None, last_done=name(m, s))

    out, n = collect()
    save_state(status="finished", current_job=None, child_pid=None, summary_table=os.path.relpath(out, BASE))
    log(f"unseen ozet tablosu: {os.path.relpath(out, BASE)} ({n} cift)")
    log("BİTTİ")


if __name__ == "__main__":
    main()
