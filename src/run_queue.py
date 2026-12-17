"""Phase 3 v2 run queue: trains and evaluates the remaining runs one at a time (one GPU job at a time).

Part 1 (37 training runs + 14 evaluations, ConvNeXt-Tiny + AugMix excluded):
  seed 42 : resnet18 x {clean, augmix, mixed_corruption} -> eval resnet18
            convnext_tiny x {clean, mixed_corruption}    -> eval convnext_tiny
            (mobilenet_v3_large seed 42 is already done and is not touched)
  gate    : seed 42 evaluations must be complete and consistent before seeds 43-46 start
  seeds 43, 44, 45, 46: resnet18 (3) -> eval, mobilenet_v3_large (3) -> eval, convnext_tiny (clean, mixed) -> eval
Part 2 (supervisor-approved activation checkpointing, 5 training runs + 5 evaluations):
  convnext_tiny augmix seeds 42..46 first, then eval convnext_tiny seeds 42..46 with all 3 strategies, each into a NEW folder
  (validation_evaluation/convnext_tiny_seed<N>_3strategies); the part-1 ConvNeXt evaluation folders are not touched,
  and their clean / mixed_corruption numbers must be reproduced by the new evaluation.

Crash safety:
  - each job writes into a ".tmp_" folder; training writes metrics.json last; when the job has finished and its outputs
    are checked, the folder is moved to its final name in one rename
  - a run with metrics.json and a non-empty model_weights.pth is complete and is skipped; an evaluation folder with
    eval_config.json and val_summary_comparison.csv is complete and is skipped
  - a ".tmp_" folder or an incomplete final folder stops the queue (nothing is deleted; the user decides)
  - never resumes from the middle of an epoch; a stopped job starts again from scratch after its folder is removed

Stops immediately on: any non-zero exit (including OOM), a partial folder, a settings mismatch, a clean validation accuracy
below 90%, or a failed seed-42 consistency gate. Never deletes, commits or pushes anything.

Usage:
  py -3.11 src/run_queue.py            run / resume the queue
  py -3.11 src/run_queue.py --status   show finished / remaining / running jobs
  py -3.11 src/run_queue.py --dry-run  check the current state and list what would run, run nothing
"""
import argparse
import csv
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import numpy as np

if not hasattr(np, "float_"):
    np.float_ = np.float64
if not hasattr(np, "int_"):
    np.int_ = np.int64

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(BASE_DIR, "src")
V2_DIR = os.path.join(BASE_DIR, "results", "phase3_v2")
RUNS_DIR = os.path.join(V2_DIR, "runs")
EVALS_DIR = os.path.join(V2_DIR, "validation_evaluation")
LOG_DIR = os.path.join(V2_DIR, "queue_logs")
QUEUE_LOG = os.path.join(LOG_DIR, "queue.log")
STATE_FILE = os.path.join(LOG_DIR, "state.json")
SPLIT_CSV = os.path.join(V2_DIR, "split", "split_v2.csv")
SPLIT_SHA = os.path.join(V2_DIR, "split", "split_v2.sha256")
HANDOVER = os.path.join(BASE_DIR, "docs", "HANDOVER.md")

TMP_PREFIX = ".tmp_"
MIN_CLEAN_VAL_ACC = 90.0
TRAIN_TIMEOUT_SEC = 8 * 3600  # ConvNeXt + AugMix with checkpointing takes ~2-3 h
EVAL_TIMEOUT_SEC = 3 * 3600

ALL_STRATEGIES = ["clean", "augmix", "mixed_corruption"]
# Part 1 excluded this pair (does not fit in 6 GB); part 2 runs it with the approved activation checkpointing.
EXCLUDED = {("convnext_tiny", "augmix")}
CKPT_TAG = "features_non_reentrant_rng_preserved"
CKPT_GRANULARITY = "per_cnblock (18 CNBlocks; stem and downsampling layers not checkpointed)"

EXPECTED_SHARED = {
    "data_version": "v2",
    "split_seed": 42,
    "epochs": 5,
    "batch_size": 32,
    "optimizer": "Adam",
    "lr": 0.001,
    "grad_clip_norm": 1.0,
    "num_workers": 4,
    "cudnn_deterministic": True,
    "cudnn_benchmark": False,
    "train_samples": 31379,
    "val_samples": 7830,
}
EXPECTED_STRATEGY = {
    "clean": {"loss": "CrossEntropy", "jsd_weight": None, "clean_prob": None},
    "augmix": {"loss": "CrossEntropy + JSD", "jsd_weight": 12.0, "augmix_severity": 3, "augmix_width": 3,
               "augmix_depth": -1, "augmix_alpha": 1.0, "augmix_all_ops": False, "clean_prob": None},
    "mixed_corruption": {"loss": "CrossEntropy", "jsd_weight": None, "clean_prob": 0.5,
                         "mixed_corruptions": ["gaussian_noise", "motion_blur", "fog", "brightness"],
                         "mixed_severities": [1, 2, 3, 4, 5]},
}


class QueueStop(Exception):
    pass


# ----------------------------------------------------------------------------------------------------------- jobs

def strategies_for(model):
    return [s for s in ALL_STRATEGIES if (model, s) not in EXCLUDED]


def build_jobs():
    jobs = []

    def group(model, seed):
        for s in strategies_for(model):
            jobs.append({"kind": "train", "model": model, "strategy": s, "seed": seed})
        jobs.append({"kind": "eval", "model": model, "seed": seed, "strategies": strategies_for(model)})

    group("resnet18", 42)
    group("convnext_tiny", 42)
    jobs.append({"kind": "gate", "seed": 42})
    for seed in (43, 44, 45, 46):
        for model in ("resnet18", "mobilenet_v3_large", "convnext_tiny"):
            group(model, seed)
    # Part 2: ConvNeXt-Tiny + AugMix with activation checkpointing. All five trainings first, then the five
    # 3-strategy evaluations into new folders (the evaluations load the CPU and GPU together, where the laptop shut down).
    for seed in (42, 43, 44, 45, 46):
        jobs.append({"kind": "train", "model": "convnext_tiny", "strategy": "augmix", "seed": seed})
    for seed in (42, 43, 44, 45, 46):
        jobs.append({"kind": "eval", "model": "convnext_tiny", "seed": seed, "strategies": list(ALL_STRATEGIES),
                     "name": f"convnext_tiny_seed{seed}_3strategies", "compare_to": f"convnext_tiny_seed{seed}"})
    return jobs


def job_name(job):
    if job["kind"] == "train":
        return f"{job['model']}_{job['strategy']}_seed{job['seed']}"
    if job["kind"] == "eval":
        return job.get("name", f"{job['model']}_seed{job['seed']}")
    return f"gate_seed{job['seed']}"


def job_label(job):
    return {"train": "train", "eval": "eval ", "gate": "gate "}[job["kind"]] + " " + job_name(job)


def final_dir(job):
    return os.path.join(RUNS_DIR if job["kind"] == "train" else EVALS_DIR, job_name(job))


# ------------------------------------------------------------------------------------------------------- helpers

def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    os.makedirs(LOG_DIR, exist_ok=True)
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    with open(QUEUE_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_state(**kw):
    os.makedirs(LOG_DIR, exist_ok=True)
    state = read_state()
    state.update(kw)
    tmp = STATE_FILE + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    os.replace(tmp, STATE_FILE)


def read_state():
    try:
        with open(STATE_FILE, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def pid_alive(pid):
    """Windows-safe liveness check (os.kill(pid, 0) would terminate the process on Windows)."""
    if not pid:
        return False
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not h:
        return False
    try:
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        return bool(ok) and code.value == STILL_ACTIVE
    finally:
        k32.CloseHandle(h)


def keep_awake(on):
    """Asks Windows not to sleep while this process runs (ES_CONTINUOUS | ES_SYSTEM_REQUIRED); no setting is changed."""
    try:
        flags = 0x80000000 | (0x00000001 | 0x00000002 if on else 0)  # + ES_DISPLAY_REQUIRED: screen stays on
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_split_hash():
    actual = sha256(SPLIT_CSV)
    with open(SPLIT_SHA) as f:
        recorded = f.read().split()[0]
    if actual != recorded:
        raise QueueStop(f"split dosyasinin hash'i kayitli degerle uyusmuyor ({actual} != {recorded})")
    return actual


# ------------------------------------------------------------------------------------------------- completeness

def train_complete(path):
    w = os.path.join(path, "model_weights.pth")
    return os.path.isfile(os.path.join(path, "metrics.json")) and os.path.isfile(w) and os.path.getsize(w) > 0


def eval_complete(path):
    return all(os.path.isfile(os.path.join(path, f)) for f in ("eval_config.json", "val_summary_comparison.csv"))


def job_complete(job):
    if job["kind"] == "train":
        return train_complete(final_dir(job))
    if job["kind"] == "eval":
        return eval_complete(final_dir(job))
    return False  # gates are re-checked every time


def find_partial_folders():
    problems = []
    for root, check in ((RUNS_DIR, train_complete), (EVALS_DIR, eval_complete)):
        if not os.path.isdir(root):
            continue
        for name in sorted(os.listdir(root)):
            path = os.path.join(root, name)
            if not os.path.isdir(path):
                continue
            if name.startswith(TMP_PREFIX):
                problems.append(f"yarim klasor (.tmp_): {os.path.relpath(path, BASE_DIR)}")
            elif not check(path):
                problems.append(f"eksik klasor: {os.path.relpath(path, BASE_DIR)}")
    return problems


# ----------------------------------------------------------------------------------------------------- checks

def check_run(job, split_hash, allow_low_acc):
    path = final_dir(job)
    cfg = load_json(os.path.join(path, "config.json"))
    metrics = load_json(os.path.join(path, "metrics.json"))
    expected = dict(EXPECTED_SHARED)
    expected.update(EXPECTED_STRATEGY[job["strategy"]])
    expected.update({"model": job["model"], "strategy": job["strategy"], "seed": job["seed"], "split_sha256": split_hash})
    diffs = [f"{k}: {cfg.get(k)!r} (beklenen {v!r})" for k, v in expected.items() if cfg.get(k) != v]
    # Activation checkpointing only for ConvNeXt + AugMix; runs from before the field existed have no key (= off).
    if (job["model"], job["strategy"]) in EXCLUDED:
        if cfg.get("activation_checkpointing") != CKPT_TAG:
            diffs.append(f"activation_checkpointing: {cfg.get('activation_checkpointing')!r} (beklenen {CKPT_TAG!r})")
        if cfg.get("activation_checkpointing_granularity") != CKPT_GRANULARITY:
            diffs.append(f"activation_checkpointing_granularity: {cfg.get('activation_checkpointing_granularity')!r}")
    elif cfg.get("activation_checkpointing", False) is not False:
        diffs.append(f"activation_checkpointing: {cfg.get('activation_checkpointing')!r} (beklenen False)")
    if diffs:
        raise QueueStop(f"ayar uyusmazligi {job_name(job)}: " + "; ".join(diffs))
    acc = metrics.get("Clean_Val_Accuracy")
    if acc is None or (acc < MIN_CLEAN_VAL_ACC and job_name(job) not in allow_low_acc):
        raise QueueStop(f"{job_name(job)} clean val dogrulugu {acc} < %{MIN_CLEAN_VAL_ACC}")
    return metrics


def read_csv_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_eval(model, seed, strategies, split_hash, allow_low_acc, name=None, compare_to=None):
    name = name or f"{model}_seed{seed}"
    path = os.path.join(EVALS_DIR, name)
    settings = read_csv_rows(os.path.join(path, "effective_settings_comparison.csv"))
    summary = {r["Strategy"]: r for r in read_csv_rows(os.path.join(path, "val_summary_comparison.csv"))}
    if sorted(summary) != sorted(strategies) or sorted(r["Strategy"] for r in settings) != sorted(strategies):
        raise QueueStop(f"degerlendirme {model}_seed{seed}: strateji listesi beklenenden farkli ({sorted(summary)})")
    for r in settings:
        if r["Data_Version"] != "v2" or r["Split_SHA256"] != split_hash or r["Cudnn_Deterministic"] != "True":
            raise QueueStop(f"degerlendirme {model}_seed{seed}: ayar tablosu tutarsiz ({r['Strategy']})")
    for s in strategies:
        run_metrics = load_json(os.path.join(RUNS_DIR, f"{model}_{s}_seed{seed}", "metrics.json"))
        row = summary[s]
        clean = float(row["Clean_Val_Acc"])
        mca = float(row["mCA_Val"])
        if abs(clean - float(run_metrics["Clean_Val_Accuracy"])) > 0.011:
            raise QueueStop(f"degerlendirme {model}_seed{seed} {s}: clean val {clean} egitimdeki "
                            f"{run_metrics['Clean_Val_Accuracy']} ile tutmuyor")
        if clean < MIN_CLEAN_VAL_ACC and f"{model}_{s}_seed{seed}" not in allow_low_acc:
            raise QueueStop(f"degerlendirme {model}_seed{seed} {s}: clean val {clean} < %{MIN_CLEAN_VAL_ACC}")
        if not (0.0 <= mca <= 100.0):
            raise QueueStop(f"degerlendirme {model}_seed{seed} {s}: mCA gecersiz ({row['mCA_Val']})")
    if compare_to:
        # Same checkpoints and deterministic corruptions: the earlier evaluation must be reproduced.
        old = {r["Strategy"]: r for r in read_csv_rows(os.path.join(EVALS_DIR, compare_to, "val_summary_comparison.csv"))}
        for s, r in old.items():
            for col in ("Clean_Val_Acc", "mCA_Val"):
                if abs(float(summary[s][col]) - float(r[col])) > 0.011:
                    raise QueueStop(f"degerlendirme {name} {s} {col}: {summary[s][col]} onceki {compare_to} "
                                    f"degerlendirmesindeki {r[col]} ile tutmuyor")
    return summary


def check_gate(seed, split_hash, allow_low_acc):
    """Seed-42 consistency gate: all seed-42 evaluations complete and consistent (MobileNet included, read-only)."""
    lines = []
    for model in ("resnet18", "mobilenet_v3_large", "convnext_tiny"):
        path = os.path.join(EVALS_DIR, f"{model}_seed{seed}")
        if not eval_complete(path):
            raise QueueStop(f"kapi seed {seed}: {model} degerlendirmesi tamam degil")
        summary = check_eval(model, seed, strategies_for(model), split_hash, allow_low_acc)
        lines.append(f"{model}: " + ", ".join(
            f"{s} clean {summary[s]['Clean_Val_Acc']} / mCA {summary[s]['mCA_Val']}" for s in strategies_for(model)))
    return lines


# ---------------------------------------------------------------------------------------------------- running

def job_log_path(job):
    return os.path.join(LOG_DIR, f"{job_name(job)}.log")


def tail_reason(log_path):
    try:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            tail = f.readlines()[-60:]
    except OSError:
        return ""
    text = "".join(tail)
    if "OutOfMemoryError" in text or "CUDA out of memory" in text:
        return "OOM"
    for line in reversed(tail):
        s = line.strip()
        if s.startswith("[ABORT]") or "Error" in s or s.startswith("RuntimeError"):
            return s[:200]
    return ""


def run_subprocess(job, cmd, timeout):
    log_path = job_log_path(job)
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as out:
        out.write(f"# {now()} {' '.join(cmd)}\n")
        out.flush()
        proc = subprocess.Popen(cmd, cwd=BASE_DIR, stdout=out, stderr=subprocess.STDOUT)
        write_state(child_pid=proc.pid)
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise QueueStop(f"{job_name(job)} {timeout // 3600} saatlik zaman asimini gecti (sonlandirildi)")
    write_state(child_pid=None)
    if code != 0:
        reason = tail_reason(log_path)
        raise QueueStop(f"{job_name(job)} hata ile bitti (cikis kodu {code}){': ' + reason if reason else ''}; "
                        f"log: {os.path.relpath(log_path, BASE_DIR)}")
    return time.time() - t0


def run_train(job, split_hash, allow_low_acc):
    name = job_name(job)
    tmp_parent = os.path.join(RUNS_DIR, TMP_PREFIX + name)
    cmd = [sys.executable, os.path.join(SRC_DIR, "train_phase3.py"), "--model", job["model"],
           "--strategy", job["strategy"], "--seed", str(job["seed"]), "--num-workers", "4",
           "--data-version", "v2", "--output-dir", tmp_parent]
    secs = run_subprocess(job, cmd, TRAIN_TIMEOUT_SEC)
    produced = os.path.join(tmp_parent, name)
    if not train_complete(produced):
        raise QueueStop(f"{name}: egitim bitti ama metrics.json / model_weights.pth eksik ({os.path.relpath(produced, BASE_DIR)})")
    if os.path.exists(final_dir(job)):
        raise QueueStop(f"{name}: hedef klasor zaten var, uzerine yazilmadi")
    os.replace(produced, final_dir(job))
    os.rmdir(tmp_parent)
    metrics = check_run(job, split_hash, allow_low_acc)
    log(f"TAMAM {name}: {secs / 60:.1f} dk (egitim {metrics['Training_Time_Sec']} sn), "
        f"clean val {metrics['Clean_Val_Accuracy']} / F1 {metrics['Clean_Val_Macro_F1']}")
    return metrics


def run_eval(job, split_hash, allow_low_acc):
    name = job_name(job)
    for s in job["strategies"]:
        run_dir = os.path.join(RUNS_DIR, f"{job['model']}_{s}_seed{job['seed']}")
        if not train_complete(run_dir):
            raise QueueStop(f"{name}: {s} kosusu tamam degil, degerlendirme yapilamaz")
    tmp_out = os.path.join(EVALS_DIR, TMP_PREFIX + name)
    cmd = [sys.executable, os.path.join(SRC_DIR, "eval_phase3_val.py"), "--data-version", "v2",
           "--model", job["model"], "--seed", str(job["seed"]), "--strategies", *job["strategies"],
           "--out-dir", tmp_out, "--num-workers", "4"]
    secs = run_subprocess(job, cmd, EVAL_TIMEOUT_SEC)
    if not eval_complete(tmp_out):
        raise QueueStop(f"{name}: degerlendirme bitti ama ciktilar eksik ({os.path.relpath(tmp_out, BASE_DIR)})")
    with open(job_log_path(job), encoding="utf-8", errors="replace") as f:
        if "[OK] Shared training settings match" not in f.read():
            raise QueueStop(f"{name}: ayar kontrolu [OK] satiri bulunamadi")
    if os.path.exists(final_dir(job)):
        raise QueueStop(f"{name}: hedef klasor zaten var, uzerine yazilmadi")
    os.replace(tmp_out, final_dir(job))
    summary = check_eval(job["model"], job["seed"], job["strategies"], split_hash, allow_low_acc,
                         job_name(job), job.get("compare_to"))
    log(f"TAMAM degerlendirme {name}: {secs / 60:.1f} dk; " + ", ".join(
        f"{s} clean {summary[s]['Clean_Val_Acc']} / mCA {summary[s]['mCA_Val']}" for s in job["strategies"]))
    return secs


def append_handover(job, train_secs, eval_secs):
    """One progress line per (model, seed) group (project rules)."""
    try:
        parts = ", ".join(f"{s} {train_secs.get(s, '?')} sn" for s in job["strategies"])
        line = (f"- {now()[:16]}: {job['model']} seed {job['seed']} tamam (kuyruk). Egitim: {parts}. "
                f"Degerlendirme {eval_secs / 60:.1f} dk: results/phase3_v2/validation_evaluation/{job_name(job)}/"
                f"val_summary_comparison.csv\n")
        with open(HANDOVER, "rb") as f:
            f.seek(-1, os.SEEK_END)
            needs_newline = f.read(1) != b"\n"
        with open(HANDOVER, "a", encoding="utf-8") as f:
            f.write(("\n" if needs_newline else "") + line)
    except OSError as e:
        log(f"UYARI: HANDOVER.md'ye yazilamadi ({e})")


# --------------------------------------------------------------------------------------------------------- main

def run_queue(dry_run, allow_low_acc, stop_after=None):
    jobs = build_jobs()
    state = read_state()
    if state.get("status") == "running" and pid_alive(state.get("pid")) and state.get("pid") != os.getpid():
        sys.exit(f"Kuyruk zaten calisiyor (PID {state['pid']}). Durum icin: py -3.11 src/run_queue.py --status")

    if not dry_run:
        write_state(pid=os.getpid(), status="running", started=now(), reason=None, current_job=None,
                    current_job_started=None, child_pid=None)
        keep_awake(True)
        log(f"KUYRUK BASLADI (PID {os.getpid()}): {sum(j['kind'] == 'train' for j in jobs)} egitim, "
            f"{sum(j['kind'] == 'eval' for j in jobs)} degerlendirme (convnext_tiny + augmix: bolum 2, "
            f"activation checkpointing ile)")
    try:
        split_hash = expected_split_hash()
        partial = find_partial_folders()
        if partial:
            raise QueueStop("; ".join(partial))

        # Already finished jobs are validated, never re-run.
        for job in jobs:
            if job["kind"] == "train" and job_complete(job):
                check_run(job, split_hash, allow_low_acc)

        train_secs = {}
        for job in jobs:
            name = job_name(job)
            if job["kind"] == "gate":
                if dry_run:
                    try:
                        check_gate(job["seed"], split_hash, allow_low_acc)
                        print(f"  kapi seed {job['seed']}: gecer")
                    except QueueStop as e:
                        print(f"  kapi seed {job['seed']}: simdi gecmez, sirasi gelince kontrol edilir ({e})")
                    continue
                lines = check_gate(job["seed"], split_hash, allow_low_acc)
                log(f"KAPI seed {job['seed']} GECTI: " + " | ".join(lines))
                continue
            if job_complete(job):
                if job["kind"] == "eval":
                    check_eval(job["model"], job["seed"], job["strategies"], split_hash, allow_low_acc,
                               job_name(job), job.get("compare_to"))
                if dry_run:
                    print(f"  atla (tamam): {job_label(job)}")
                continue
            if dry_run:
                print(f"  calisir:      {job_label(job)}")
                continue

            partial = find_partial_folders()
            if partial:
                raise QueueStop("; ".join(partial))
            write_state(current_job=job_label(job), current_job_started=now())
            log(f"BASLADI {job_label(job)}")
            if job["kind"] == "train":
                m = run_train(job, split_hash, allow_low_acc)
                train_secs[job["strategy"]] = m["Training_Time_Sec"]
            else:
                eval_secs = run_eval(job, split_hash, allow_low_acc)
                # Training times always come from this (model, seed)'s own metrics.json (part 2 runs all
                # trainings before the evaluations, so times kept in memory could belong to another seed).
                train_secs = {s: load_json(os.path.join(RUNS_DIR, f"{job['model']}_{s}_seed{job['seed']}",
                                                        "metrics.json")).get("Training_Time_Sec")
                              for s in job["strategies"]}
                append_handover(job, train_secs, eval_secs)
                train_secs = {}
            write_state(current_job=None, current_job_started=None)
            if stop_after and name == stop_after:
                write_state(status="paused", reason=f"--stop-after {stop_after}")
                log(f"DURAKLADI: --stop-after {stop_after} tamamlandi (hata yok)")
                return

        if dry_run:
            print("Kuru calistirma: durum tutarli, hicbir sey calistirilmadi.")
        else:
            write_state(status="finished", current_job=None, reason=None)
            log("BİTTİ")
    except QueueStop as e:
        if dry_run:
            print(f"DURDU: {e}")
            sys.exit(1)
        write_state(status="stopped", reason=str(e), child_pid=None)
        log(f"DURDU: {e}")
        sys.exit(1)
    except Exception as e:  # unexpected error in the queue itself
        if dry_run:
            raise
        write_state(status="stopped", reason=f"{type(e).__name__}: {e}", child_pid=None)
        log(f"DURDU: kuyruk hatasi {type(e).__name__}: {e}")
        sys.exit(1)
    finally:
        if not dry_run:
            keep_awake(False)


def show_status():
    jobs = [j for j in build_jobs() if j["kind"] != "gate"]
    state = read_state()
    alive = pid_alive(state.get("pid"))
    done = [j for j in jobs if job_complete(j)]
    pending = [j for j in jobs if not job_complete(j)]
    n_train = sum(j["kind"] == "train" for j in jobs)
    print(f"Kuyruk: {sum(j['kind'] == 'train' and job_complete(j) for j in jobs)}/{n_train} egitim, "
          f"{sum(j['kind'] == 'eval' and job_complete(j) for j in jobs)}/{len(jobs) - n_train} degerlendirme tamam "
          f"(bolum 2: convnext_tiny + augmix, checkpointing ile)")
    status = state.get("status", "hic baslatilmadi")
    if status == "running" and not alive:
        status = "running yaziyor ama surec yok (beklenmedik kapanma; yarim klasor olabilir)"
    print(f"Durum: {status}" + (f" | PID {state.get('pid')}" if state.get("pid") else ""))
    if state.get("current_job") and alive:
        print(f"Su an calisan: {state['current_job']} (baslangic {state.get('current_job_started')})")
    if state.get("reason"):
        print(f"Sebep: {state['reason']}")
    partial = find_partial_folders()
    if alive and state.get("current_job"):
        running_tmp = TMP_PREFIX + state["current_job"].split()[-1]
        partial = [p for p in partial if not p.rstrip().endswith(running_tmp)]
    if partial:
        print("Yarim/eksik klasorler: " + "; ".join(partial))
    print(f"Biten ({len(done)}): " + (", ".join(job_name(j) for j in done) or "-"))
    print(f"Kalan ({len(pending)}): " + (", ".join(job_name(j) for j in pending) or "-"))
    if os.path.isfile(QUEUE_LOG):
        with open(QUEUE_LOG, encoding="utf-8") as f:
            last = f.readlines()[-1:]
        if last:
            print("Log son satir: " + last[0].rstrip())


def main():
    ap = argparse.ArgumentParser(description="Phase 3 v2 run queue")
    ap.add_argument("--status", action="store_true", help="show progress and exit")
    ap.add_argument("--dry-run", action="store_true", help="check state and list jobs without running anything")
    ap.add_argument("--allow-low-acc", nargs="*", default=[],
                    help="run names (e.g. resnet18_clean_seed43) explicitly accepted below the 90%% clean val threshold")
    ap.add_argument("--stop-after", default=None,
                    help="exit cleanly after this job (e.g. convnext_tiny_seed42_3strategies) has finished")
    args = ap.parse_args()
    if args.status:
        show_status()
    else:
        run_queue(args.dry_run, set(args.allow_low_acc), args.stop_after)


if __name__ == "__main__":
    main()
