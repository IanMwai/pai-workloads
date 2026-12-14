#!/usr/bin/env python3
"""Synthetic GPU load for characterization runs: `burn --pattern step ...`.

Patterns:

  step       hold load for --hold s, idle for --gap s, --cycles times
  sustained  load for --minutes
  burst      --cycles short bursts of --hold s at random gaps up to --gap s
  staircase  each device alone in turn (--hold on, --gap off), then all of
             them together: per-card slot estimates, a measured check of the
             GPU-to-DAQ wiring (one channel rises, the others stay flat) and
             crosstalk, in one run. Measure every DAQ channel while it runs.
  levels     one load phase per entry of --levels (duty fractions, e.g.
             0.25,0.5,0.75,1) or --power-limits (watts, full load under each
             nvidia-smi power limit), with --gap idle between them. More than
             two calibration points tell a fixed DAQ-vs-NVML offset from a
             proportional one.

--devices picks the CUDA devices to load (default 0). Device numbers follow
nvidia-smi order (CUDA_DEVICE_ORDER=PCI_BUS_ID is set unless you set it), and
CUDA_VISIBLE_DEVICES still narrows what is visible. --duty below 1 loads each
device for that fraction of every --period seconds and idles the rest, so
power settles at an intermediate level. --lead-in adds idle time first, which
gives a clean baseline and an unmistakable first edge for aligning clocks
when the DAQ and the GPUs are on different machines (the lab PC and gamma).

--power-limits changes a setting every user of the machine shares. It needs
root (it runs `sudo -n nvidia-smi` when not root), checks that it can set the
limit before any load starts, and restores each card's original limit when
the run ends, fails or is stopped.

    pai hardware --name g2_step_10m -- /opt/vllm/bin/python -m pai_workloads.burn --pattern step --cycles 5
    burn --pattern staircase --devices 0,1,2,3 --lead-in 60 --dry-run

Writes <run>/workload/meta.json and a phase log so the dataset knows exactly
when load was on, on which devices, at which duty and power limit.
Standard library + torch.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

DTYPES = ("float16", "float32")


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _floats(text: str | None) -> list[float]:
    return [float(x) for x in text.split(",") if x.strip()] if text else []


def device_list(text: str) -> list[int]:
    devices = [int(x) for x in str(text).split(",") if x.strip()]
    if not devices or len(set(devices)) != len(devices) or min(devices) < 0:
        raise ValueError("--devices needs distinct non-negative device numbers, e.g. 0 or 0,1,2,3")
    return devices


# --------------------------------------------------------------------------- plans

def phases(args) -> list[tuple[str, float]]:
    """(kind, seconds) for the single-level patterns (step, sustained, burst)."""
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


def build_plan(args) -> list[dict]:
    """Every phase: kind, seconds, the devices loaded, duty and power limit."""
    devices = device_list(args.devices)
    duty = float(getattr(args, "duty", 1.0))
    if not 0 < duty <= 1:
        raise ValueError("--duty must be in (0, 1]")
    levels, limits = _floats(getattr(args, "levels", None)), _floats(getattr(args, "power_limits", None))

    def load(seconds, on, duty=duty, limit=None):
        return {"kind": "load", "seconds": float(seconds), "devices": list(on), "duty": duty, "power_limit_w": limit}

    def idle(seconds):
        return {"kind": "idle", "seconds": float(seconds), "devices": [], "duty": 0.0, "power_limit_w": None}

    if args.pattern in ("step", "sustained", "burst"):
        if levels or limits:
            raise ValueError("--levels and --power-limits belong to --pattern levels")
        plan = [load(s, devices) if kind == "load" else idle(s) for kind, s in phases(args)]
    elif args.pattern == "staircase":
        if levels or limits:
            raise ValueError("--levels and --power-limits belong to --pattern levels")
        plan = []
        for device in devices:
            plan += [load(args.hold, [device]), idle(args.gap)]
        plan.append(load(args.hold, devices))
    elif args.pattern == "levels":
        if bool(levels) == bool(limits):
            raise ValueError("--pattern levels needs exactly one of --levels (duty fractions) or --power-limits (W)")
        if any(not 0 < x <= 1 for x in levels):
            raise ValueError("--levels are duty fractions in (0, 1]")
        if any(x <= 0 for x in limits):
            raise ValueError("--power-limits are positive watts")
        steps = [load(args.hold, devices, duty=x) for x in levels] or \
            [load(args.hold, devices, duty=1.0, limit=x) for x in limits]
        plan = []
        for step in steps:
            plan += [step, idle(args.gap)]
        plan = plan[:-1]
    else:
        raise ValueError(args.pattern)
    if getattr(args, "lead_in", 0):
        plan.insert(0, idle(args.lead_in))
    return plan


# --------------------------------------------------------------------------- power limits

def smi_target(device: int) -> str:
    """nvidia-smi -i value for CUDA device ``device`` (honours CUDA_VISIBLE_DEVICES)."""
    visible = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
    if visible:
        if device >= len(visible):
            raise ValueError(f"device {device} is not visible (CUDA_VISIBLE_DEVICES={','.join(visible)})")
        return visible[device]
    return str(device)


class PowerLimits:
    """Set nvidia-smi power limits; always put the originals back."""
    def __init__(self, devices: list[int], run=subprocess.run):
        self.targets = {d: smi_target(d) for d in devices}
        self.run = run
        self.original: dict[int, float] = {}
        prefix = [] if (hasattr(os, "geteuid") and os.geteuid() == 0) else ["sudo", "-n"]
        self.smi = prefix + ["nvidia-smi"]

    def _query(self, target: str) -> float:
        out = self.run(["nvidia-smi", "-i", target, "--query-gpu=power.limit", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, check=True, timeout=30)
        return float(out.stdout.strip().splitlines()[0])

    def _set(self, target: str, watts: float) -> None:
        self.run(self.smi + ["-i", target, "-pl", f"{watts:g}"], capture_output=True, text=True,
                 check=True, timeout=30)

    def _range(self, target: str) -> tuple[float, float]:
        out = self.run(["nvidia-smi", "-i", target, "--query-gpu=power.min_limit,power.max_limit",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=30)
        low, high = (float(x) for x in out.stdout.strip().splitlines()[0].split(","))
        return low, high

    def prepare(self, wanted: list[float] = ()) -> None:
        """Record the current limits, check the range, prove they can be set, before any load."""
        for device, target in self.targets.items():
            self.original[device] = self._query(target)
            if wanted:
                low, high = self._range(target)
                outside = [w for w in wanted if not low <= w <= high]
                if outside:
                    raise RuntimeError(f"GPU {target} accepts power limits {low:g}-{high:g} W, not {outside}")
        for device, target in self.targets.items():
            try:
                self._set(target, self.original[device])
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(f"cannot set the power limit on GPU {target} ({(exc.stderr or '').strip()}); "
                                   "--power-limits needs root or passwordless sudo for nvidia-smi") from exc

    def apply(self, watts: float | None) -> None:
        for device, target in self.targets.items():
            self._set(target, self.original[device] if watts is None else watts)

    def restore(self) -> list[str]:
        problems = []
        for device, target in self.targets.items():
            if device in self.original:
                try:
                    self._set(target, self.original[device])
                except (OSError, subprocess.SubprocessError) as exc:
                    problems.append(f"GPU {target}: {exc}")
        return problems


# --------------------------------------------------------------------------- load

def _load_device(torch, tensor, end, duty, period, stop):
    """Keep one device busy until ``end`` at ``duty`` (fraction of each period)."""
    a = tensor
    device = a.device
    if hasattr(torch.cuda, "set_device"):
        torch.cuda.set_device(device)  # each worker thread needs its card current for cuBLAS
    while time.monotonic() < end and not stop.is_set():
        cycle_start = time.monotonic()
        busy_until = min(end, cycle_start + duty * period) if duty < 1 else end
        while time.monotonic() < busy_until and not stop.is_set():
            a = (a @ a).tanh()
            # Synchronize every step, so load stops when the phase says it does
            # (queued kernels would otherwise run on into the next phase).
            torch.cuda.synchronize(device)
        if duty < 1:
            rest = min(end, cycle_start + period) - time.monotonic()
            if rest > 0:
                stop.wait(rest)
    return a


def run_phase(torch, tensors, phase, period, stop) -> None:
    end = time.monotonic() + phase["seconds"]
    if phase["kind"] == "idle" or not phase["devices"]:
        stop.wait(max(0.0, end - time.monotonic()))
        return
    threads = [threading.Thread(target=_load_device, args=(torch, tensors[d], end, phase["duty"], period, stop),
                                daemon=True) for d in phase["devices"]]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


# --------------------------------------------------------------------------- main

def write_meta(args, plan, log_name: str) -> None:
    run_dir = os.environ.get("PAI_RUN_DIR")
    if not run_dir:
        return
    meta = {
        "workload": "burn", "workload_version": "0.2.0", "type": "synthetic",
        "pattern": args.pattern, "hold_s": args.hold, "gap_s": args.gap, "cycles": args.cycles,
        "minutes": args.minutes, "matrix": args.size, "dtype": args.dtype, "seed": args.seed,
        "devices": device_list(args.devices), "duty": args.duty, "period_s": args.period,
        "levels": _floats(args.levels) or None, "power_limits_w": _floats(args.power_limits) or None,
        "lead_in_s": args.lead_in, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER"),
        "planned_s": sum(p["seconds"] for p in plan), "phases": plan, "phase_log": log_name,
        "run_id": os.environ.get("PAI_RUN_ID"),
    }
    path = Path(run_dir) / "workload" / "meta.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pattern", choices=["step", "sustained", "burst", "staircase", "levels"], default="step")
    p.add_argument("--devices", default="0", help="CUDA devices to load, nvidia-smi order (e.g. 0,1,2,3)")
    p.add_argument("--hold", type=float, default=60.0, help="seconds of load per phase")
    p.add_argument("--gap", type=float, default=60.0, help="seconds idle between phases (max, for burst)")
    p.add_argument("--cycles", type=int, default=5)
    p.add_argument("--minutes", type=float, default=10.0, help="sustained: total minutes")
    p.add_argument("--lead-in", type=float, default=0.0, help="idle seconds before the first phase")
    p.add_argument("--duty", type=float, default=1.0, help="fraction of each --period under load (0-1]")
    p.add_argument("--period", type=float, default=0.1, help="duty-cycle period in seconds")
    p.add_argument("--levels", help="levels pattern: duty fractions, e.g. 0.25,0.5,0.75,1")
    p.add_argument("--power-limits", help="levels pattern: nvidia-smi power limits in W, e.g. 150,200,250,280")
    p.add_argument("--dtype", choices=DTYPES, default="float16")
    p.add_argument("--size", type=int, default=8192,
                   help="matrix size (8192 float16 saturates a Titan RTX; use ~4096 for float32 with --duty)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dry-run", action="store_true", help="print the phase plan, touch no GPU")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        plan = build_plan(args)
    except ValueError as exc:
        print(f"[burn] {exc}", file=sys.stderr)
        return 2
    if args.period <= 0 or args.size < 1:
        print("[burn] --period and --size must be positive", file=sys.stderr)
        return 2
    total = sum(p["seconds"] for p in plan)
    print(f"[burn] {args.pattern}: {len(plan)} phases, {total / 60:.1f} min total, devices {args.devices}")
    if args.dry_run:
        for p in plan:
            extra = ""
            if p["kind"] == "load":
                extra = f" devices={','.join(map(str, p['devices']))}"
                if p["duty"] < 1:
                    extra += f" duty={p['duty']:g}"
                if p["power_limit_w"]:
                    extra += f" limit={p['power_limit_w']:g}W"
            print(f"  {p['kind']:5s} {p['seconds']:7.1f} s{extra}")
        return 0

    # Number devices the way nvidia-smi does, so --devices 2 is the card the
    # GPU map calls index 2 (CUDA's default order is fastest first).
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    import torch  # noqa: WPS433  (optional dependency, only for the real thing)

    if not torch.cuda.is_available():
        sys.exit("[burn] no CUDA device visible (set CUDA_VISIBLE_DEVICES)")
    devices = device_list(args.devices)
    if max(devices) >= torch.cuda.device_count():
        sys.exit(f"[burn] --devices {args.devices}: only {torch.cuda.device_count()} CUDA device(s) visible")
    dtype = getattr(torch, args.dtype)
    names = {d: torch.cuda.get_device_name(d) for d in devices}
    run_dir = os.environ.get("PAI_RUN_DIR")
    log_path = (Path(run_dir) / "workload" / "burn_phases.jsonl") if run_dir else Path("burn_phases.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_meta(args, plan, log_path.name)

    limits = PowerLimits(devices) if any(p["power_limit_w"] for p in plan) else None
    stop = threading.Event()

    def stopped(signum, frame):
        raise KeyboardInterrupt  # so the finally below restores power limits

    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), stopped)
    tensors = {d: torch.randn(args.size, args.size, device=torch.device(f"cuda:{d}"), dtype=dtype) for d in devices}
    code = 0
    with open(log_path, "w") as log:
        log.write(json.dumps({"devices": names, "pattern": args.pattern, "dtype": args.dtype,
                              "started": _now()}) + "\n")
        try:
            if limits:
                limits.prepare([p["power_limit_w"] for p in plan if p["power_limit_w"]])
            for i, phase in enumerate(plan):
                if limits and phase["kind"] == "load":
                    limits.apply(phase["power_limit_w"])
                t0 = time.time()
                log.write(json.dumps(dict(phase, phase=i, planned_s=phase["seconds"], start=_now())) + "\n")
                log.flush()
                desc = f"devices {','.join(map(str, phase['devices']))}" if phase["kind"] == "load" else ""
                print(f"[burn] phase {i}: {phase['kind']} for {phase['seconds']:.0f} s {desc} "
                      f"({time.strftime('%H:%M:%S')})", flush=True)
                run_phase(torch, tensors, phase, args.period, stop)
                log.write(json.dumps({"phase": i, "kind": phase["kind"], "end": _now(),
                                      "actual_s": round(time.time() - t0, 3)}) + "\n")
                log.flush()
        except KeyboardInterrupt:
            stop.set()
            code = 130
            log.write(json.dumps({"interrupted": _now()}) + "\n")
        except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
            code = 2
            print(f"[burn] {exc}", file=sys.stderr)
        finally:
            stop.set()
            if limits:
                problems = limits.restore()
                for problem in problems:
                    print(f"[burn] WARNING: could not restore the power limit on {problem}", file=sys.stderr)
                log.write(json.dumps({"power_limits_restored": not problems, "original_w": limits.original}) + "\n")
            log.write(json.dumps({"ended": _now()}) + "\n")
    print(f"[burn] done; phase log: {log_path}")
    return code


if __name__ == "__main__":
    sys.exit(main())
