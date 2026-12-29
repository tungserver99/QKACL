"""Sequential W3 Llama-3.1 experiment driver. Resume completed arms only."""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
MODEL = "meta-llama/Llama-3.1-8B"
LEGACY_COMMIT = "fd6973998670253f9cc092605363bfdeb285a978"
K_CACHE_COMMIT = "6d65b284e16cec8c8a6850589878616594b704be"
PRE_SCRATCH_COMMIT = "3cf11064988608d5873b0855e2f7898d4af41121"
TASKS = ("arc_easy", "arc_challenge", "hellaswag", "piqa", "winogrande")
METRICS = {"arc_easy": "acc", "arc_challenge": "acc_norm",
           "hellaswag": "acc_norm", "piqa": "acc", "winogrande": "acc"}
ARMS = {
    "base": ("none", False, False),
    "clc_q": ("q", False, False),
    "clc_qk": ("qk", False, False),
    "clc_all": ("all", False, False),
    "q": ("none", True, False),
    "qk": ("none", True, True),
    "clc_other_qk": ("all_but_qk", True, True),
}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@lru_cache(maxsize=16)
def k_only_migration(old_commit, new_commit):
    """Recognize the K-cache upgrade while retaining each result's original SHA."""
    if old_commit not in (LEGACY_COMMIT, K_CACHE_COMMIT, PRE_SCRATCH_COMMIT) or not new_commit:
        return False
    try:
        ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", K_CACHE_COMMIT, new_commit],
                                  cwd=ROOT, capture_output=True)
        if ancestor.returncode:
            return False
        changes = subprocess.check_output(
            ["git", "diff", "--name-only", old_commit, new_commit, "--"],
            cwd=ROOT, text=True).splitlines()
    except (OSError, subprocess.CalledProcessError):
        return False
    allowed = {"src/attention/k_stats.py", "src/post_correction/k_alc.py", "src/calibration.py",
               "run_w3_llama31.py", "run_w3_llama31.sbatch", "README.md", ".gitignore"}
    return all(p in allowed or p.startswith("tests/") for p in changes)


def comparable_config(config):
    result = {key: value for key, value in config.items()}
    args = result.get("arguments")
    if isinstance(args, list):
        ignored = {"--output-dir", "--calib-cache-dir", "--eval-cache-dir"}
        normalized = []
        skip_value = False
        for value in args:
            if skip_value:
                skip_value = False
                continue
            if value in ignored:
                skip_value = True
                continue
            normalized.append(value)
        result["arguments"] = normalized
    return result


def compatible_config(old, new):
    if old == new:
        return True
    if not isinstance(old, dict) or not isinstance(new, dict):
        return False
    a, b = old.get("git_commit"), new.get("git_commit")
    return (bool(a and b) and comparable_config({k: v for k, v in old.items() if k != "git_commit"})
            == comparable_config({k: v for k, v in new.items() if k != "git_commit"})
            and k_only_migration(a, b))


def arm_complete(folder, config):
    try:
        summary = read_json(folder / "summary.json")
        return (compatible_config(read_json(folder / "config.json"), config)
                and summary.get("status") == "completed"
                and has_metrics(summary)
                and (folder / "layers.json").exists())
    except (OSError, ValueError):
        return False


def metric_value(metrics, task, metric):
    vals = metrics.get(task, {})
    return vals.get(metric + ",none", vals.get(metric))


def has_metrics(summary):
    return (all((summary.get("ppl", {}).get(f"wikitext2_{c}") or {}).get("perplexity") is not None
                for c in (2048, 8192))
            and all(metric_value(summary.get("lm_eval", {}), t, m) is not None
                    for t, m in METRICS.items()))


def report_row(folder):
    try:
        s = read_json(folder / "summary.json")
    except (OSError, ValueError):
        s = {}
    row = {"seed": folder.parent.name, "arm": folder.name, "status": s.get("status", "incomplete")}
    for context in (2048, 8192):
        row[f"ppl_{context}"] = (s.get("ppl", {}).get(f"wikitext2_{context}") or {}).get("perplexity")
    metrics = s.get("lm_eval", {})
    for task, metric in METRICS.items():
        val = metric_value(metrics, task, metric)
        row[f"{task}_{metric}_pct"] = None if val is None else val * 100
    vals = [row[f"{t}_{m}_pct"] for t, m in METRICS.items()]
    row["accuracy_mean_pct"] = sum(vals) / len(vals) if all(v is not None for v in vals) else None
    layers = s.get("layers", {})
    for key in ("q_flips_total", "key_flips_total", "clc_flips_total", "qk_time_s",
                "key_time_s", "q_flip_fraction", "key_flip_fraction", "correction_peak_mem_gb"):
        row[key] = layers.get(key)
    for stage in ("diag_before", "diag_after_q", "diag_after"):
        for metric in ("kl_full", "proxy_full", "kl_q_only", "kl_k_only", "kl_mq", "kl_qf"):
            row[f"{stage}_{metric}"] = (layers.get(stage) or {}).get(metric)
    return row


def write_reports(root, folders=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if folders is None:
        folders = sorted(p for p in root.glob("seed*/*") if p.is_dir())
    rows = [report_row(p) for p in folders]
    if not rows:
        rows = [report_row(root / "seed42" / "fp")]
    cols = list(rows[0])
    def fmt(v):
        return "NA" if v is None else f"{v:.5g}" if isinstance(v, float) else str(v)
    csv_tmp = root / "summary.csv.tmp"
    with csv_tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows({k: fmt(v) for k, v in r.items()} for r in rows)
    os.replace(csv_tmp, root / "summary.csv")
    md = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    md += ["| " + " | ".join(fmt(r[k]) for k in cols) + " |" for r in rows]
    tmp = root / "summary.md.tmp"
    tmp.write_text("\n".join(md) + "\n", encoding="utf-8")
    os.replace(tmp, root / "summary.md")


def command_for(model, seed, base, arm, folder):
    clc, q, k = ARMS.get(arm, ("none", False, False))
    cache_root = Path(os.getenv("QKACL_CACHE_ROOT", ROOT / "data/cache"))
    cmd = [sys.executable, "-u", str(ROOT / "run_qk.py"), "--model-path", model,
           "--base", "none" if arm == "fp" else base, "--bits", "3", "--group-size", "128",
           "--dtype", "bf16", "--device", "cuda", "--seed", str(seed),
           "--clc-targets", clc, "--qk-correct", "full" if q else "none",
           "--qk-strata", "1", "--qk-opt-seqs", "64", "--qk-accept-seqs", "16",
           "--qk-queries-per-seq", "256", "--qk-cov-queries-per-seq", "32",
           "--qk-accept-queries-per-seq", "32", "--qk-damping", "0.01",
           "--qk-batch-init", "64", "--qk-batch-max", "512", "--qk-row-cap", "4",
           "--qk-max-rounds", "200", "--qk-refresh-every", "10", "--qk-patience", "8",
           "--calib-dataset", "c4", "--n-calib", "128", "--calib-seqlen", "2048",
           "--inps-device", "cpu", "--diag", "--diag-seqs", "8", "--diag-seqlen", "2048",
           "--ppl-contexts", "2048", "8192", "--lm-eval-tasks", *TASKS,
           "--calib-cache-dir", str(cache_root / "calibration"),
           "--eval-cache-dir", str(cache_root / "eval"),
           "--output-dir", str(folder.parent), "--run-name", folder.name, "--managed-run"]
    if k:
        cmd.append("--key-pass")
    return cmd


def preflight(model, root):
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=False)
    except ImportError:
        pass
    missing = [m for m in ("torch", "transformers", "datasets", "accelerate", "lm_eval",
                           "numpy", "tqdm") if importlib.util.find_spec(m) is None]
    if missing:
        raise RuntimeError("Missing dependencies: " + ", ".join(missing) + ". Install requirements before running.")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for the default experiment.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA device must support BF16.")
    c4_file = os.getenv("QKACL_C4_TRAIN_FILE")
    if c4_file and not Path(c4_file).is_file():
        raise RuntimeError(f"Staged C4 shard not found: {c4_file}")
    root.mkdir(parents=True, exist_ok=True)
    print(f"[preflight] GPU={torch.cuda.get_device_name()} free disk={shutil.disk_usage(root).free / 1e9:.1f} GB", flush=True)
    local = Path(model).expanduser()
    if local.is_dir():
        if not (local / "config.json").exists() or not any(
            (local / name).exists() for name in ("model.safetensors", "model.safetensors.index.json",
                                                "pytorch_model.bin", "pytorch_model.bin.index.json")):
            raise RuntimeError("Local model directory lacks config or model weights.")
    else:
        from huggingface_hub import snapshot_download
        try:
            cached = Path(snapshot_download(model, local_files_only=True))
        except Exception:
            cached = None
        if cached is not None:
            if not (cached / "config.json").is_file():
                raise RuntimeError(f"Cached model snapshot is incomplete: {cached}")
            weight_index = next((p for p in (cached / "model.safetensors.index.json",
                                             cached / "pytorch_model.bin.index.json") if p.is_file()), None)
            if weight_index is not None:
                index = read_json(weight_index)
                missing_weights = sorted({name for name in index.get("weight_map", {}).values()
                                          if not (cached / name).is_file()})
                if missing_weights:
                    raise RuntimeError(f"Cached model snapshot lacks weight shards: {missing_weights}")
            elif not any((cached / name).is_file() for name in
                         ("model.safetensors", "pytorch_model.bin")):
                raise RuntimeError(f"Cached model snapshot has no complete weight file: {cached}")
            print(f"[preflight] using cached model snapshot {cached}", flush=True)
            return
        from huggingface_hub import get_hf_file_metadata, hf_hub_url
        try:
            get_hf_file_metadata(hf_hub_url(model, "model.safetensors.index.json"),
                                 token=os.getenv("HF_TOKEN") or None)
        except Exception as exc:
            raise RuntimeError(
                "Model is not cached locally and the Hub is unreachable. Stage the complete model snapshot "
                "on shared storage and pass its directory with --model-path, or enable Hub access."
            ) from exc


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default=os.getenv("QKACL_MODEL_PATH", MODEL))
    parser.add_argument("--output-root", type=Path,
                        default=Path(os.getenv("QKACL_OUTPUT_ROOT", ROOT / "results/llama31_8b_w3g128")))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be unique")
    root = args.output_root.resolve()
    jobs = [(args.seeds[0], "fp", "fp")]
    jobs += [(seed, base, arm) for seed in args.seeds for base in ("rtn", "awq") for arm in ARMS]
    folders = [root / f"seed{seed}" / ("fp" if arm == "fp" else f"{base}_{arm}")
               for seed, base, arm in jobs]
    if args.dry_run:
        for (seed, base, arm), folder in zip(jobs, folders):
            print(folder, command_for(args.model_path, seed, base, arm, folder))
        return 0
    try:
        preflight(args.model_path, root)
    except Exception as exc:
        print(f"[preflight failed] {exc}\nSummary: {root / 'summary.md'}", flush=True)
        if root.exists():
            write_reports(root, folders)
        return 1
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    failed = False
    for (seed, base, arm), folder in zip(jobs, folders):
        cmd = command_for(args.model_path, seed, base, arm, folder)
        config = {"seed": seed, "base": base, "arm": arm, "model": args.model_path,
                  "git_commit": commit, "arguments": cmd[3:]}
        if arm_complete(folder, config):
            print(f"[skip] {folder}", flush=True)
            continue
        if (folder / "config.json").exists():
            try:
                old = read_json(folder / "config.json")
            except (OSError, ValueError):
                old = None
            if old and "arguments" in old and not compatible_config(old, config):
                print(f"[conflict] {folder}; choose a new output root", flush=True)
                failed = True
                continue
            if old and old.get("git_commit") != commit and compatible_config(old, config):
                print(f"[rerun incomplete] {folder} from {old.get('git_commit')}", flush=True)
        folder.mkdir(parents=True, exist_ok=True)
        atomic_json(folder / "config.json", config)
        atomic_json(folder / "summary.json", {"status": "running"})
        print(f"[{datetime.now(timezone.utc).isoformat()}] {folder}", flush=True)
        try:
            with (folder / "run.log").open("w", encoding="utf-8") as log:
                proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, encoding="utf-8", errors="replace", bufsize=1)
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                code = proc.wait()
            if code:
                raise RuntimeError(f"run_qk exited {code}")
            summary = read_json(folder / "summary.json")
            if not has_metrics(summary):
                raise RuntimeError("Missing PPL or zero-shot metrics")
            if arm == "fp" and not (folder / "layers.json").exists():
                atomic_json(folder / "layers.json", [])
            if not (folder / "layers.json").exists():
                raise RuntimeError("Missing layer report")
            summary["status"] = "completed"
            atomic_json(folder / "summary.json", summary)
        except Exception as exc:
            failed = True
            atomic_json(folder / "summary.json", {"status": "failed", "error": str(exc)})
            print(f"[failed] {folder}: {exc}", flush=True)
        finally:
            atomic_json(folder / "config.json", config)
            write_reports(root, folders)
    write_reports(root, folders)
    print(f"Summary: {root / 'summary.md'}", flush=True)
    if failed or not all(arm_complete(f, {"seed": seed, "base": base, "arm": arm,
                    "model": args.model_path, "git_commit": commit,
                    "arguments": command_for(args.model_path, seed, base, arm, f)[3:]})
                    for (seed, base, arm), f in zip(jobs, folders)):
        return 1
    print("[done] All arms and default metrics completed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
