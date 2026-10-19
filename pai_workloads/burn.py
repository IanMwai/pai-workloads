#!/usr/bin/env python3
"""Synthetic GPU load for characterization runs: `burn --pattern step ...`.

Patterns (all on the GPU CUDA sees as device 0, so pick the card with
CUDA_VISIBLE_DEVICES):

  step       hold full load for --hold s, idle for --gap s, --cycles times
  sustained  full load for --minutes
  burst      --cycles short bursts of --hold s at random gaps up to --gap s

These are the runs that let anyone calibrate the shunt channels against
nvidia-smi, estimate the PCIe-slot share of the power, and see the card's
thermal response, so they are measured with the default (10 kHz) config.
Needs a Python with torch+CUDA, e.g. /opt/vllm/bin/python on gamma2:

    pai hardware --name g2_step_10m -- /opt/vllm/bin/python -m pai_workloads.burn --pattern step --cycles 5

Writes <run>/workload/meta.json and a phase log so the dataset knows exactly
when load was on. Standard library + torch.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import sys
import time
from pathlib import Path


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def phases(args) -> list[tuple[str, float]]:
    rng = random.Random(args.seed)
    if args.pattern == "sustained":
        return [("load", args.minutes * 60.0)]
    if args.pattern == "step":
        out = []
        for _ in range(args.cycles):
            out += [("load", args.hold), ("idle", args.gap)]
        return out[:-1]  # no trailing idle
    if args.pattern == "burst":
        out = []
        for _ in range(args.cycles):
            out += [("load", args.hold), ("idle", rng.uniform(1.0, args.gap))]
        return out[:-1]
    raise ValueError(args.pattern)


def write_meta(args, plan, log_name: str) -> None:
    run_dir = os.environ.get("PAI_RUN_DIR")
    if not run_dir:
        return
    meta = {
        "workload": "burn", "workload_version": "0.1.0", "type": "synthetic",
        "pattern": args.pattern, "hold_s": args.hold, "gap_s": args.gap, "cycles": args.cycles,
        "minutes": args.minutes, "matrix": args.size, "dtype": "float16", "seed": args.seed,
        "planned_s": sum(d for _, d in plan), "phase_log": log_name,
        "run_id": os.environ.get("PAI_RUN_ID"),
    }
    path = Path(run_dir) / "workload" / "meta.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2, sort_keys=True))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pattern", choices=["step", "sustained", "burst"], default="step")
    p.add_argument("--hold", type=float, default=60.0, help="seconds of load per cycle")
    p.add_argument("--gap", type=float, default=60.0, help="seconds idle per cycle (max, for burst)")
    p.add_argument("--cycles", type=int, default=5)
    p.add_argument("--minutes", type=float, default=10.0, help="sustained: total minutes")
    p.add_argument("--size", type=int, default=8192, help="matrix size (8192 saturates a Titan RTX)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dry-run", action="store_true", help="print the phase plan, touch no GPU")
    args = p.parse_args(argv)

    plan = phases(args)
    total = sum(d for _, d in plan)
    print(f"[burn] {args.pattern}: {len(plan)} phases, {total / 60:.1f} min total")
    if args.dry_run:
        for kind, d in plan:
            print(f"  {kind:5s} {d:7.1f} s")
        return 0

    import torch  # noqa: WPS433  (optional dependency, only for the real thing)

    if not torch.cuda.is_available():
        sys.exit("[burn] no CUDA device visible (set CUDA_VISIBLE_DEVICES)")
    dev = torch.device("cuda:0")
    name = torch.cuda.get_device_name(dev)
    run_dir = os.environ.get("PAI_RUN_DIR")
    log_path = (Path(run_dir) / "workload" / "burn_phases.jsonl") if run_dir else Path("burn_phases.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_meta(args, plan, log_path.name)
    a = torch.randn(args.size, args.size, device=dev, dtype=torch.float16)
    with open(log_path, "w") as log:
        log.write(json.dumps({"device": name, "pattern": args.pattern, "started": _now()}) + "\n")
        for i, (kind, dur) in enumerate(plan):
            t0 = time.time()
            log.write(json.dumps({"phase": i, "kind": kind, "planned_s": dur, "start": _now()}) + "\n")
            log.flush()
            print(f"[burn] phase {i}: {kind} for {dur:.0f} s  ({time.strftime('%H:%M:%S')})")
            if kind == "load":
                while time.time() - t0 < dur:
                    a = (a @ a).tanh()
                torch.cuda.synchronize()
            else:
                time.sleep(dur)
            log.write(json.dumps({"phase": i, "kind": kind, "end": _now(), "actual_s": round(time.time() - t0, 3)}) + "\n")
            log.flush()
        log.write(json.dumps({"ended": _now()}) + "\n")
    print(f"[burn] done; phase log: {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
