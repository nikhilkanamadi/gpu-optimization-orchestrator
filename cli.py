#!/usr/bin/env python3
"""
CLI for GPU Optimization Orchestrator.

Usage:
  python cli.py status              # Show GPU status
  python cli.py run script.py       # Run script with best GPU
  python cli.py run script.py -d 0  # Run on device 0
"""

import argparse
import json
import sys
from pathlib import Path

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gpu_orchestrator import GPUMonitor, GPUOrchestrator
from gpu_orchestrator.config import OptimizationConfig


def cmd_status(_args: argparse.Namespace) -> int:
    monitor = GPUMonitor()
    n = monitor.get_device_count()
    if n == 0:
        print("No GPUs detected.")
        return 0
    print(f"GPUs: {n}\n")
    for s in monitor.get_all_stats():
        util = f"{s.utilization_pct}%" if s.utilization_pct is not None else "N/A"
        print(f"  [{s.device_id}] {s.name}")
        print(f"      Memory: {s.memory_used_mb:.0f} / {s.memory_total_mb:.0f} MB used ({s.memory_used_fraction*100:.1f}%)")
        print(f"      Utilization: {util}")
        print()
    best = monitor.best_device_for_workload()
    if best is not None:
        print(f"Suggested device for new workload: {best}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    script = Path(args.script)
    if not script.exists():
        print(f"Error: script not found: {script}", file=sys.stderr)
        return 1
    orchestrator = GPUOrchestrator()
    config = orchestrator.suggest_config(prefer_device_id=args.device)
    if args.device is not None:
        config.device_id = args.device
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.mixed_precision:
        config.use_mixed_precision = True
    extra = list(args.extra) if args.extra else None
    return orchestrator.run_script(script, config, extra_args=extra)


def main() -> int:
    parser = argparse.ArgumentParser(description="GPU Optimization Orchestrator CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    status_p = sub.add_parser("status", help="Show GPU status and suggested device")
    status_p.set_defaults(func=cmd_status)

    run_p = sub.add_parser("run", help="Run a script with GPU orchestration")
    run_p.add_argument("script", help="Path to Python script to run")
    run_p.add_argument("-d", "--device", type=int, default=None, help="GPU device ID (default: auto)")
    run_p.add_argument("-b", "--batch-size", type=int, default=None, help="Batch size hint")
    run_p.add_argument("--mixed-precision", action="store_true", help="Use mixed precision (FP16)")
    run_p.add_argument("extra", nargs="*", help="Extra arguments passed to script")
    run_p.set_defaults(func=cmd_run)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
