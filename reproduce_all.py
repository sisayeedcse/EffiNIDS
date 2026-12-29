"""End-to-End Reproducibility Runner for EffiNIDS (ICEEICT 2027, Paper ID 3073).

Lets the author or reviewers/judges execute any individual experiment, regenerate all
figures, verify every manuscript table against CSVs, or reproduce the entire study from
scratch while saving timestamped execution logs into results/logs/.

Usage examples (from repository root d:\\UNSW-NB15-Research):
  # Fast verification of every paper number & figure (~3 seconds):
  .\\.venv\\Scripts\\python.exe reproduce_all.py --mode verify

  # Regenerate all publication figures fresh from saved CSVs (~10 seconds):
  .\\.venv\\Scripts\\python.exe reproduce_all.py --mode figures

  # Run a single experiment live with saved log (e.g., exp4, exp3b, exp5, exp1):
  .\\.venv\\Scripts\\python.exe reproduce_all.py --step exp4

  # Run the complete experimental suite + figures + verification end-to-end (~45-60 min):
  .\\.venv\\Scripts\\python.exe reproduce_all.py --mode full
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "results" / "logs"

STEPS: Dict[str, Tuple[str, List[str], str]] = {
    "exp1": (
        "Experiment 1: 5-Seed Replication, Exact McNemar & Dual TOST",
        [sys.executable, "-u", str(ROOT / "scripts" / "exp1_multiseed_mcnemar.py")],
        "~10-12 min",
    ),
    "exp2": (
        "Experiment 2: Post-OHE k-Sweep & Pre-OHE Raw-Field Sweep",
        [sys.executable, "-u", str(ROOT / "scripts" / "exp2_k_sweep_raw_fields.py")],
        "~12-15 min",
    ),
    "exp2e": (
        "Experiment 2e: 5-Seed Compact Pre-OHE Frontier Validation",
        [sys.executable, "-u", str(ROOT / "scripts" / "exp2e_top_raw_multiseed.py")],
        "~2-3 min",
    ),
    "exp4": (
        "Experiment 4: Exact-Pattern Overlap & Conflicting-Label Audit",
        [sys.executable, "-u", str(ROOT / "scripts" / "exp4_conflict_and_compact_audit.py")],
        "~1 min",
    ),
    "audit": (
        "Audit Control: Sparse vs. Dense Baseline Fairness & Preliminary CV",
        [sys.executable, "-u", str(ROOT / "scripts" / "audit_fairness_and_cv.py")],
        "~2-3 min",
    ),
    "exp5": (
        "Experiment 5: Strictly Nested 3-Fold Training-CV & 5-Seed Confirmatory Test",
        [sys.executable, "-u", str(ROOT / "scripts" / "exp5_train_cv_confirmatory.py")],
        "~18-22 min",
    ),
    "exp3b": (
        "Experiment 3B: Coupled Single-Call (Prep+Pure=E2E) 30-Round Latency Benchmark",
        [sys.executable, "-u", str(ROOT / "scripts" / "exp3b_coupled_latency_benchmark.py"), "--reps", "30"],
        "~8-9 min (run on idle CPU)",
    ),
    "exp3_legacy": (
        "Legacy Experiment 3: Original Uncoupled 30-Round Latency Benchmark",
        [sys.executable, "-u", str(ROOT / "scripts" / "exp3_latency_benchmark.py"), "--reps", "30"],
        "~6-7 min",
    ),
    "figures": (
        "Generate All Publication Figures (Vector PDF + 300-DPI PNG)",
        [sys.executable, "-u", str(ROOT / "scripts" / "generate_paper_figures.py")],
        "~10 sec",
    ),
    "verify": (
        "Verify All Manuscript Tables, Statistics & Zero-Inversion Assertions",
        [sys.executable, "-u", str(ROOT / "scripts" / "verify_paper_numbers.py")],
        "~3 sec",
    ),
}

FULL_ORDER = ["exp1", "exp2", "exp2e", "exp4", "audit", "exp5", "exp3b", "figures", "verify"]


def run_step(step_key: str, run_stamp: str) -> None:
    desc, cmd, est = STEPS[step_key]
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / f"{run_stamp}_{step_key}.log"

    print("\n" + "#" * 84)
    print(f"# [{step_key}] {desc} (Est: {est})")
    print(f"# Command : {' '.join(cmd)}")
    print(f"# Log file: {log_path}")
    print("#" * 84)

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as lf:
        lf.write(f"Step: {step_key} - {desc}\nStarted: {dt.datetime.now().isoformat()}\nCommand: {' '.join(cmd)}\n\n")
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
        rc = proc.wait()
        elapsed = time.perf_counter() - t0
        footer = f"\nFinished with exit code {rc} in {elapsed:.1f}s ({dt.datetime.now().isoformat()})\n"
        lf.write(footer)
        print(footer.strip())

    if rc != 0:
        raise SystemExit(f"Step '{step_key}' failed with exit code {rc}. See {log_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce EffiNIDS experiments, figures, and verification checks.")
    parser.add_argument(
        "--mode",
        choices=["verify", "figures", "full"],
        default=None,
        help="Preset workflow: verify (~3s), figures (~10s), or full (~45-60m).",
    )
    parser.add_argument(
        "--step",
        choices=list(STEPS.keys()),
        action="append",
        help="Run one or more specific steps (can be passed multiple times).",
    )
    parser.add_argument(
        "--include-legacy-exp3",
        action="store_true",
        help="When using --mode full, also re-run legacy uncoupled exp3_latency_benchmark.py.",
    )
    args = parser.parse_args()

    if args.step:
        plan = list(args.step)
    elif args.mode == "verify":
        plan = ["verify"]
    elif args.mode == "figures":
        plan = ["figures", "verify"]
    elif args.mode == "full":
        plan = list(FULL_ORDER)
        if args.include_legacy_exp3:
            plan.insert(plan.index("exp3b"), "exp3_legacy")
    else:
        parser.print_help()
        print("\nAvailable steps:")
        for k, (desc, _, est) in STEPS.items():
            print(f"  {k:12s} ({est:25s}) - {desc}")
        return

    run_stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    total_t0 = time.perf_counter()
    for step_key in plan:
        run_step(step_key, run_stamp)

    print(f"\nAll planned steps {plan} completed successfully in {time.perf_counter() - total_t0:.1f}s.")
    print(f"Execution logs saved under: {LOGS_DIR}")


if __name__ == "__main__":
    main()
