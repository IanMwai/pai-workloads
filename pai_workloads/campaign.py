#!/usr/bin/env python3
"""Run a list of measured runs back to back: `pai-campaign run campaign.yaml`.

A campaign file names the runs that make up a dataset slice, each one a
`pai hardware` invocation with its config, name and bracketed workload, plus
the inference servers some of them need. The runner starts a server when a
run needs it (and stops it when the next run needs another or none), waits
for it to answer, runs `pai hardware ... -- <workload>` (which blocks until
the acquisition finalizes; archive verification is separate), logs the outcome, idles for the cooldown, and carries
on after a failure. Rerunning the same file skips runs that already
succeeded, so a campaign can be resumed after a reboot. The campaign log and
server logs go to --log-dir, else $PAI_CAMPAIGN_LOGS (gamma2 sets it to a
shared folder so anyone can resume anyone's campaign), else next to the file.

    pai-campaign run campaigns/gamma2-week1.yaml            # go
    pai-campaign run campaigns/gamma2-week1.yaml --dry-run  # print the plan
    pai-campaign run ... --only g2_idle_1h,g2_nhpp_qwen7b_sin24 --rerun

Campaign file (YAML, or JSON with the same shape):

    pipeline: /opt/pai/paihardware-gamma2   # where `pai` and configs/ live
    gpu_index: 1                             # CUDA_VISIBLE_DEVICES for servers and workloads
                                             # (a run may set its own gpu_index, e.g. "0,1,2,3")
    cooldown_sec: 600                        # idle gap after each run
    servers:
      qwen7b:
        command: vllm serve Qwen/Qwen2.5-7B-Instruct --dtype half --max-model-len 4096 --port 8001
        url: http://127.0.0.1:8001/v1
        ready_timeout_sec: 900
    runs:
      - name: g2_idle_1h
        workload: sleep 3600
      - name: g2_nhpp_qwen7b_sin24
        server: qwen7b                       # optional per run: config: <file in configs/>, test: true
        workload: nhpp-load --url {server.url} --model Qwen/Qwen2.5-7B-Instruct --hours 24

A server with `instances: N` is N servers, one per entry of `gpu_indices`, on
ports base_port, base_port+1, ... (`{port}` and `{gpu}` in command and url).
They start together, each sees only its own GPU, and `{server.url_flags}` in
a workload expands to `--url <first> --url <second> ...` for nhpp-load:

    servers:
      qwen7b_x4:
        instances: 4
        gpu_indices: [0, 1, 2, 3]
        base_port: 8001
        command: vllm serve ... --port {port}
        url: http://127.0.0.1:{port}/v1

While it runs, the campaign holds a reservation on the machine (`pai reserve`),
so other people's `pai hardware` refuses to start in the gaps between runs;
its own runs carry the reservation token. Each run is also given
PAI_WORKLOAD_VERSION (this repo's commit) for the manifest.

Someone who needs the machine for a short run pauses the campaign instead of
stopping it:

    pai-campaign pause campaigns/gamma2-azure4.yaml --reason "20-minute check"
    pai-campaign resume campaigns/gamma2-azure4.yaml

The campaign finishes its current run, stops its servers, marks its
reservation paused (`pai status` shows who paused it and why) and waits. On
resume it waits for any measurement in progress to finish, takes the
reservation back, cools down and carries on. `pause --now` stops the current
run instead; that run is kept as a partial run and redone from the start.

Standard library only (PyYAML is used when installed; JSON always works).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


# --------------------------------------------------------------------------- campaign file

def load_campaign(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        try:
            import yaml  # type: ignore
        except ImportError:
            try:
                data = json.loads(text)
            except ValueError:
                sys.exit(f"{path}: PyYAML is not installed; write the campaign as JSON or `pip install pyyaml`")
        else:
            data = yaml.safe_load(text)
    if not isinstance(data, dict) or not isinstance(data.get("runs"), list) or not data["runs"]:
        sys.exit(f"{path}: needs a top-level 'runs' list")
    data.setdefault("servers", {})
    data.setdefault("cooldown_sec", 0)
    data.setdefault("pipeline", ".")
    seen = set()
    for i, run in enumerate(data["runs"]):
        if run.get("research"):
            run.setdefault("workload", "pai-research signal")
        for key in ("name", "workload"):
            if not run.get(key):
                sys.exit(f"{path}: runs[{i}] needs '{key}'")
        if run["name"] in seen:
            sys.exit(f"{path}: duplicate run name {run['name']!r}")
        seen.add(run["name"])
        if "workload_seconds" in run:
            import math
            value = float(run["workload_seconds"])
            if not math.isfinite(value) or value <= 0:
                sys.exit(f"{path}: workload_seconds must be finite and positive")
        if data.get("research_assets"):
            import math
            actors = run.get("research", {}).get("actors", [])
            assigned = run.get("gpu_indices", [])
            if not assigned or len(set(assigned)) != len(assigned) or any(type(g) is not int or g not in range(4) for g in assigned):
                sys.exit(f"{path}: distinct physical gpu_indices in 0..3 are required")
            if actors and set(a["gpu"] for a in actors) != set(assigned):
                sys.exit(f"{path}: measured GPUs must exactly match actor assignments")
            for actor in actors:
                if actor.get("kind") not in ("idle", "llm", "embedding", "vision", "train", "forecast"):
                    sys.exit(f"{path}: unsupported research actor kind")
                if not isinstance(actor.get("seed"), int):
                    sys.exit(f"{path}: actor seed must be an integer")
                for key in ("batch", "epochs", "cycle_seconds", "active_seconds"):
                    if key in actor and (not math.isfinite(float(actor[key])) or actor[key] <= 0):
                        sys.exit(f"{path}: actor {key} must be finite and positive")
                if actor.get("active_seconds", 0) > actor.get("cycle_seconds", float("inf")):
                    sys.exit(f"{path}: active_seconds must fit within cycle_seconds")
            if run.get("server"):
                server_gpus = data["servers"].get(run["server"], {}).get("gpu_indices", [])
                if not set(server_gpus).issubset(assigned):
                    sys.exit(f"{path}: server GPUs must be measured as part of the run")
            if not math.isfinite(float(run.get("workload_seconds", 0))) or run.get("workload_seconds", 0) <= 0:
                sys.exit(f"{path}: research runs need a finite workload_seconds")
        if run.get("server") and run["server"] not in data["servers"]:
            sys.exit(f"{path}: run {run['name']!r} uses unknown server {run['server']!r}")
    for name, spec in data["servers"].items():
        try:
            server_instances(name, spec)
        except (ValueError, KeyError, TypeError) as exc:
            sys.exit(f"{path}: {exc}")
    return data


def server_instances(name: str, spec: dict) -> list[tuple[str, dict]]:
    """One (name, spec) per server process. `instances: N` fans out over gpu_indices."""
    count = int(spec.get("instances", 1))
    if count <= 1 and "{port}" not in str(spec.get("command", "")):
        return [(name, spec)]
    gpus = list(spec.get("gpu_indices") or [])
    if len(gpus) != count:
        raise ValueError(f"server {name}: instances ({count}) needs one gpu_indices entry per instance")
    base = int(spec.get("base_port", 8001))
    out = []
    for k, gpu in enumerate(gpus):
        port = base + k
        fill = lambda text: str(text).replace("{port}", str(port)).replace("{gpu}", str(gpu))
        sub_spec = {key: value for key, value in spec.items() if key not in ("instances", "base_port")}
        sub_spec.update(command=fill(spec["command"]), url=fill(spec.get("url", "http://127.0.0.1:{port}/v1")),
                        gpu_indices=[gpu], port=port)
        if spec.get("health"):
            sub_spec["health"] = fill(spec["health"])
        out.append((f"{name}[{k}]", sub_spec))
    return out


def server_placeholders(name: str, spec: dict) -> dict:
    """Values for `{server.<key>}`: the spec's own keys plus url/urls/url_flags."""
    values = dict(spec)
    instances = server_instances(name, spec)
    urls = [s["url"] for _, s in instances]
    values.update(url=urls[0], urls=",".join(urls), url_flags=" ".join(f"--url {u}" for u in urls),
                  n=len(urls))
    return values


def server_layout(name: str, spec: dict) -> list[dict]:
    """[{url, gpu_index, port}] per instance, for the workload's meta.json."""
    return [{"name": n, "url": s["url"], "gpu_index": (s.get("gpu_indices") or [None])[0], "port": s.get("port")}
            for n, s in server_instances(name, spec)]


def expand_workload(run: dict, server: dict | None, server_name: str | None = None) -> list[str]:
    """`{server.url}`-style placeholders, then shell-split."""
    text = str(run["workload"])
    if server:
        values = server_placeholders(server_name or run.get("server") or "server", server)
        for key, value in values.items():
            text = text.replace("{server.%s}" % key, str(value))
    return shlex.split(text)


def cuda_devices(value) -> str:
    """A gpu_index (int, "0,1" or [0, 1]) as a CUDA_VISIBLE_DEVICES value."""
    if isinstance(value, (list, tuple)):
        return ",".join(str(v) for v in value)
    return str(value)


def pai_command(campaign: dict, run: dict, workload: list[str]) -> list[str]:
    cmd = ["pai", "hardware", "--name", run["name"]]
    if campaign.get("research_assets"):
        from .research import mapped_gpus
        rows = mapped_gpus(campaign["gpu_map"], run["gpu_indices"])
        cmd += ["--gpus", ",".join(r["daq_label"] for r in rows),
                "--nvml-gpus", ",".join(r["uuid"] for r in rows)]
    if run.get("config"):
        cmd += ["--config", str(Path(campaign["pipeline"]) / "configs" / run["config"])]
    if run.get("test"):
        cmd.append("--test")
    if run.get("operator"):
        cmd += ["--operator", run["operator"]]
    if run.get("workload_seconds"):
        cmd += ["--workload-seconds", str(run["workload_seconds"])]
    return cmd + ["--"] + workload


# --------------------------------------------------------------------------- servers

class Server:
    def __init__(self, name: str, spec: dict, env: dict):
        self.name, self.spec, self.env = name, spec, env
        self.proc: subprocess.Popen | None = None
        self.log_path: Path | None = None

    def is_ready(self) -> bool:
        url = self.spec.get("health") or self.spec["url"].rstrip("/") + "/models"
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                return 200 <= resp.status < 300
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def start(self, log_dir: Path) -> None:
        if self.launch(log_dir):
            self.wait_ready()

    def launch(self, log_dir: Path) -> bool:
        """Start the process; False when a server already answers at the URL."""
        if self.is_ready():
            if self.spec.get("refuse_existing"):
                raise RuntimeError("Research collection requires an owned server; stop the existing server first")
            print(f"[campaign] server {self.name} already answering at {self.spec['url']}")
            return False
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / f"server_{self.name}_{dt.datetime.now():%Y%m%d_%H%M%S}.log"
        print(f"[campaign] starting server {self.name}: {self.spec['command']}  (log: {self.log_path})")
        self.proc = subprocess.Popen(shlex.split(self.spec["command"]), env=self.env,
                                     stdout=open(self.log_path, "ab"), stderr=subprocess.STDOUT,
                                     start_new_session=True)
        return True

    def wait_ready(self) -> None:
        assert self.proc is not None
        deadline = time.time() + float(self.spec.get("ready_timeout_sec", 900))
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server {self.name} exited with {self.proc.returncode}; see {self.log_path}")
            if self.is_ready():
                print(f"[campaign] server {self.name} ready")
                return
            time.sleep(5)
        self.stop()
        raise RuntimeError(f"server {self.name} not ready after {self.spec.get('ready_timeout_sec', 900)} s")

    def stop(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            self.proc = None
            return
        print(f"[campaign] stopping server {self.name}")
        os.killpg(self.proc.pid, signal.SIGTERM)
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait()
        self.proc = None


class ServerGroup:
    """Several servers (one per GPU) started and stopped together."""
    def __init__(self, name: str, members: list[Server]):
        self.name, self.members = name, members

    def start(self, log_dir: Path) -> None:
        launched = []
        try:
            for member in self.members:
                if member.launch(log_dir):
                    launched.append(member)
            for member in launched:
                member.wait_ready()
        except BaseException:
            self.stop()
            raise
        print(f"[campaign] server group {self.name}: {len(self.members)} servers ready")

    def stop(self) -> None:
        for member in self.members:
            member.stop()


def build_servers(campaign: dict, env: dict) -> dict:
    servers = {}
    for name, spec in campaign["servers"].items():
        members = []
        for sub_name, sub_spec in server_instances(name, spec):
            server_env = dict(env)
            if campaign.get("research_assets"):
                from .research import mapped_gpus
                rows = mapped_gpus(campaign["gpu_map"], sub_spec["gpu_indices"])
                server_env["CUDA_VISIBLE_DEVICES"] = ",".join(row["uuid"] for row in rows)
                sub_spec = dict(sub_spec, refuse_existing=True)
            elif sub_spec.get("gpu_indices"):
                server_env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in sub_spec["gpu_indices"])
            members.append(Server(sub_name, sub_spec, server_env))
        servers[name] = members[0] if len(members) == 1 and members[0].name == name else ServerGroup(name, members)
    return servers


# --------------------------------------------------------------------------- reservation

class Reservation:
    """`pai reserve` for the campaign's lifetime; lapses on its own if we die."""
    def __init__(self, campaign: dict, name: str, env: dict):
        import secrets
        self.campaign, self.name, self.env = campaign, name, env
        self.token = secrets.token_hex(8)
        self.active = False

    def _pai(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["pai", "reserve", *args], cwd=self.campaign["pipeline"], env=self.env,
                              capture_output=True, text=True, timeout=30)

    def set(self, remaining_sec: float | None, gpus: str = "") -> bool:
        """Create or refresh. False (with a message) when another reservation holds the machine."""
        args = ["set", "--name", self.name, "--token", self.token, "--pid", str(os.getpid())]
        if remaining_sec:
            args += ["--hours", f"{remaining_sec / 3600 + 1:.2f}"]  # one hour of slack
        if gpus:
            args += ["--gpus", gpus]
        try:
            result = self._pai(*args)
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"[campaign] WARNING: could not reserve the machine ({exc}); continuing without a reservation")
            return True
        output = (result.stdout + result.stderr).strip()
        if result.returncode == 0:
            if not self.active:
                print(f"[campaign] reserved the machine for {self.name} (pai status shows it to everyone)")
            self.active = True
            return True
        if "invalid choice" in output:
            print("[campaign] WARNING: this pipeline has no `pai reserve`; other users are not warned about the campaign")
            return True
        print(f"[campaign] {output}")
        return False

    def pause(self, by: str, reason: str) -> None:
        if self.active:
            try:
                self._pai("pause", "--token", self.token, "--by", by or "", "--reason", reason or "")
            except (OSError, subprocess.SubprocessError):
                pass

    def resume(self) -> None:
        if self.active:
            try:
                self._pai("resume", "--token", self.token)
            except (OSError, subprocess.SubprocessError):
                pass

    def clear(self) -> None:
        if not self.active:
            return
        try:
            self._pai("clear", "--token", self.token)
        except (OSError, subprocess.SubprocessError):
            pass  # it lapses anyway once this process exits
        self.active = False


def remaining_seconds(campaign: dict, runs: list[dict]) -> float | None:
    """Expected time left (workloads + cooldowns), if every run states its length."""
    if not runs or any(not run.get("workload_seconds") for run in runs):
        return None
    return sum(float(run["workload_seconds"]) + 300 for run in runs) + \
        float(campaign.get("cooldown_sec") or 0) * (len(runs) - 1)


def reserved_gpus(campaign: dict, runs: list[dict]) -> str:
    """DAQ labels the campaign measures, for `pai status` ("" = not known)."""
    if campaign.get("research_assets"):
        try:
            from .research import mapped_gpus
            indices = sorted({g for run in runs for g in run.get("gpu_indices", [])})
            return ",".join(row["daq_label"] for row in mapped_gpus(campaign["gpu_map"], indices))
        except (OSError, ValueError, KeyError):
            return ""
    return ""


# --------------------------------------------------------------------------- pause and resume

PAUSE_POLL_SEC = 5.0


class Control:
    """Files beside the campaign log that let other shells pause a running campaign.

    ``<stem>.runner.json`` - the running campaign (pid), so `pause` can tell
    a live campaign from a finished one; ``<stem>.current.json`` - the run in
    progress, for the `pause --now` warning; ``<stem>.pause.json`` - a pause
    request (who, why, now?), removed by `resume`.
    """
    def __init__(self, log_dir: Path, stem: str):
        self.runner = log_dir / f"{stem}.runner.json"
        self.current = log_dir / f"{stem}.current.json"
        self.pause = log_dir / f"{stem}.pause.json"

    @staticmethod
    def read(path: Path) -> dict | None:
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    @staticmethod
    def write(path: Path, data: dict) -> None:
        tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data, indent=2))
        os.replace(tmp, path)  # needs only write access to the (shared) folder

    @staticmethod
    def remove(path: Path) -> None:
        try:
            path.unlink()
        except FileNotFoundError:
            pass

    def running(self) -> dict | None:
        record = self.read(self.runner)
        if not record:
            return None
        try:
            os.kill(int(record["pid"]), 0)
        except PermissionError:
            return record  # alive, run by another user (the pai service)
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return record

    def pause_request(self) -> dict | None:
        return self.read(self.pause)


def daq_busy(campaign: dict, env: dict) -> str | None:
    """The measurement holding the DAQ (from `pai status --json`), or None."""
    try:
        result = subprocess.run(["pai", "status", "--json"], cwd=campaign["pipeline"], env=env,
                                capture_output=True, text=True, timeout=30)
        record = json.loads(result.stdout or "{}") if result.returncode == 0 else {}
    except (OSError, ValueError, subprocess.SubprocessError):
        return None  # older pai without --json: pai hardware itself will refuse if busy
    run = record.get("active_run") if isinstance(record, dict) else None
    if not run:
        return None
    return f"{run.get('run_id', '?')} (started by {run.get('operator') or 'unknown'})"


def cmd_pause(args) -> int:
    path = Path(args.campaign).resolve()
    control = Control(log_directory(args.log_dir, path), path.stem)
    if not control.running():
        print(f"[campaign] {path.stem} is not running; nothing to pause.")
        return 1
    import getpass
    current = control.read(control.current)
    if args.now and current:
        started = dt.datetime.fromisoformat(current["started"])
        hours = (dt.datetime.now(dt.timezone.utc) - started).total_seconds() / 3600
        if not args.yes:
            print(f"[campaign] --now stops {current['name']} after {hours:.1f} h. Those hours are kept as a "
                  "partial run, and the whole run is redone from the start after resume.")
            print("[campaign] Repeat with --yes to stop it now, or leave out --now to pause after it.")
            return 1
    request = {"by": getpass.getuser(), "reason": args.reason or "", "now": bool(args.now),
               "requested_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    control.write(control.pause, request)
    if current and not args.now:
        end = current.get("expected_end")
        print(f"[campaign] {path.stem} will pause after {current['name']}"
              + (f" (expected to end about {end})." if end else "."))
    else:
        print(f"[campaign] {path.stem} will pause within a few seconds.")
    print(f"[campaign] Check with `pai status`; resume with: pai-campaign resume {args.campaign}")
    return 0


def cmd_resume(args) -> int:
    path = Path(args.campaign).resolve()
    control = Control(log_directory(args.log_dir, path), path.stem)
    if not control.pause_request():
        print(f"[campaign] {path.stem} is not paused.")
        return 1
    control.remove(control.pause)
    print(f"[campaign] {path.stem} resumes once no other measurement holds the DAQ.")
    return 0


def _pause_watcher(proc, pause_file: Path, flag: dict, stop) -> None:
    """In run_one: stop the run when someone asks for `pause --now`."""
    while not stop.wait(PAUSE_POLL_SEC):
        request = Control.read(pause_file)
        if request and request.get("now") and proc.poll() is None:
            print(f"[campaign] pause --now requested by {request.get('by')}; stopping the current run")
            flag["stopped"] = True
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            return


# --------------------------------------------------------------------------- runner

def read_log(log_path: Path) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if "name" in rec:
                done[rec["name"]] = rec
    return done


def measurement_status(run_dir: str | None) -> str:
    if not run_dir:
        return "unverified"
    try:
        data = json.loads((Path(run_dir) / "manifest.json").read_text())
        if data.get("supervision") and data.get("storage", {}).get("status") != "verified":
            return "unverified"
        if data.get("workload_exit_code"):
            return "error"
        return str(data.get("status", "unverified"))
    except (OSError, ValueError, AttributeError, TypeError):
        return "unverified"


def previous_success(record: dict) -> bool:
    return record.get("exit") == 0 and measurement_status(record.get("run_dir")) == "completed"


def run_one(campaign: dict, run: dict, env: dict, log) -> dict:
    server_spec = campaign["servers"].get(run.get("server")) if run.get("server") else None
    workload = run.get("_prepared_workload") or expand_workload(run, server_spec)
    cmd = pai_command(campaign, run, workload)
    rec = {"name": run["name"], "started": dt.datetime.now(dt.timezone.utc).isoformat(), "command": cmd}
    if run.get("_fingerprint"):
        from .provenance import FINGERPRINT_VERSION
        rec["fingerprint"] = run["_fingerprint"]
        rec["fingerprint_version"] = FINGERPRINT_VERSION
    print(f"[campaign] >>> {run['name']}: {' '.join(shlex.quote(c) for c in cmd)}")
    run_dir = None
    proc = None
    import threading
    paused_now: dict = {}
    watch_stop = threading.Event()
    try:
        child_env = dict(env, PYTHONUNBUFFERED="1")
        proc = subprocess.Popen(cmd, cwd=campaign["pipeline"], env=child_env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
        assert proc.stdout is not None
        if run.get("_pause_file"):
            import threading
            watcher = threading.Thread(target=_pause_watcher, daemon=True,
                                       args=(proc, Path(run["_pause_file"]), paused_now, watch_stop))
            watcher.start()
        for line in proc.stdout:
            sys.stdout.write(line)
            if line.startswith("[INFO] Run directory:"):
                run_dir = line.split(":", 1)[1].strip()
        code = proc.wait()
    except KeyboardInterrupt:
        code = 130
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)
        print("[campaign] interrupted; stage did not succeed")
    except FileNotFoundError:
        code = 127
        print("[campaign] `pai` not found on PATH")
    watch_stop.set()
    status = measurement_status(run_dir)
    if code == 0 and status != "completed":
        print(f"[campaign] measurement status is {status}, despite pai exit 0; recording failure")
        code = 1
    if paused_now.get("stopped"):
        code = code or 1  # never counts as done: the run is redone after resume
        rec["stopped_for_pause"] = True
    rec.update(ended=dt.datetime.now(dt.timezone.utc).isoformat(), exit=code, run_dir=run_dir,
               acquisition_status=status)
    log.write(json.dumps(rec) + "\n")
    log.flush()
    print(f"[campaign] <<< {run['name']} exit {code}" + (f"  ({run_dir})" if run_dir else ""))
    return rec


def log_directory(explicit: str | None, campaign_path: Path) -> Path:
    """Where the campaign log and server logs live; must be writable by whoever runs it."""
    for candidate in (explicit, os.environ.get("PAI_CAMPAIGN_LOGS")):
        if candidate:
            d = Path(candidate).expanduser()
            d.mkdir(parents=True, exist_ok=True)
            return d
    if os.access(campaign_path.parent, os.W_OK):
        return campaign_path.parent
    d = Path.home() / ".pai" / "campaigns"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cmd_run(args) -> int:
    path = Path(args.campaign).resolve()
    campaign = load_campaign(path)
    campaign["pipeline"] = str(Path(campaign["pipeline"]).expanduser().resolve())
    log_dir = log_directory(args.log_dir, path)
    log_path = log_dir / f"{path.stem}.log.jsonl"
    done = read_log(log_path)
    only = set(args.only.split(",")) if args.only else None
    plan = []
    for run in campaign["runs"]:
        if only and run["name"] not in only:
            continue
        prev = done.get(run["name"])
        same_definition = True
        if campaign.get("research_assets"):
            from .research import fingerprint
            try: run["_fingerprint"] = fingerprint(campaign, run)
            except (OSError, ValueError) as exc:
                print(f"[campaign] research inputs are not prepared: {exc}")
                return 2
            same_definition = bool(prev and prev.get("fingerprint") == run["_fingerprint"])
            if prev and not same_definition and getattr(args, "trust_previous", False) \
                    and not prev.get("fingerprint_version"):
                # Written before the fingerprint was narrowed to measurement code; the
                # operator vouches that nothing measurement-relevant changed since.
                same_definition = True
        if prev and same_definition and previous_success(prev) and not args.rerun:
            print(f"[campaign] skip {run['name']}: completed {prev.get('ended', '')[:19]} ({prev.get('run_dir')})")
            continue
        plan.append(run)
    stages = list(dict.fromkeys(run.get("stage") for run in campaign["runs"] if run.get("stage")))
    requested_stage = getattr(args, "stage", None)
    all_stages = getattr(args, "all_stages", False)
    if requested_stage:
        if requested_stage not in stages:
            print(f"[campaign] unknown stage {requested_stage!r}; choose: {', '.join(stages) or '(no stages defined)'}")
            return 2
        plan = [run for run in plan if run.get("stage") == requested_stage]
    if plan and campaign.get("one_stage_at_a_time"):
        if any(not run.get("stage") for run in campaign["runs"]):
            print("[campaign] one_stage_at_a_time requires a stage on every run")
            return 2
        if not all_stages:
            selected_stage = plan[0]["stage"]
            plan = [run for run in plan if run["stage"] == selected_stage]
            print(f"[campaign] stage {selected_stage}; this invocation stops after this stage")
            if not args.dry_run:
                earlier = set(stages[:stages.index(selected_stage)])
                outstanding = [run["name"] for run in campaign["runs"]
                               if run["stage"] in earlier and not previous_success(done.get(run["name"], {}))]
                if outstanding:
                    print(f"[campaign] finish earlier stages first: {', '.join(outstanding)}")
                    return 2
    if not plan:
        print("[campaign] nothing to do")
        return 0

    env = dict(os.environ)
    if campaign.get("gpu_index") is not None:
        env["CUDA_VISIBLE_DEVICES"] = cuda_devices(campaign["gpu_index"])
    if campaign.get("research_assets"):
        from .research import preflight
        try:
            preflight(campaign, plan, hardware=not args.dry_run)
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
            print(f"[campaign] research preflight failed: {exc}; no measurements started")
            return 2
    if campaign.get("preflight_traces"):
        # Validate all selected traces before starting a server or any DAQ run.
        for run in plan:
            spec = campaign["servers"].get(run.get("server")) if run.get("server") else None
            workload = expand_workload(run, spec)
            if workload and Path(workload[0]).name == "nhpp-load" and "--trace" in workload:
                check = workload + ["--dry-run", "--require-full-window"]
                print(f"[campaign] preflight {run['name']}", flush=True)
                try:
                    rc = subprocess.run(check, cwd=campaign["pipeline"], env=env).returncode
                except OSError as exc:
                    print(f"[campaign] preflight failed: {exc}")
                    return 2
                if rc:
                    print(f"[campaign] preflight failed for {run['name']}; no measurements started")
                    return 2
    if args.dry_run:
        for run in plan:
            server_spec = campaign["servers"].get(run.get("server")) if run.get("server") else None
            cmd = pai_command(campaign, run, expand_workload(run, server_spec))
            gpus = f"gpus={cuda_devices(run['gpu_index'])} " if run.get("gpu_index") is not None else ""
            print(f"  {run['name']:32s} server={run.get('server') or '-':10s} {gpus}"
                  + " ".join(shlex.quote(c) for c in cmd))
        print(f"[campaign] {len(plan)} run(s); cooldown {campaign['cooldown_sec']} s; "
              f"CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '(unset)')}; log {log_path}")
        return 0

    from .provenance import workload_version
    env.setdefault("PAI_WORKLOAD_VERSION", workload_version())
    reservation = Reservation(campaign, path.stem, env)
    if not reservation.set(remaining_seconds(campaign, plan), reserved_gpus(campaign, plan)):
        print("[campaign] another campaign or person has reserved this machine; nothing started")
        return 2
    env["PAI_RESERVATION_TOKEN"] = reservation.token

    servers = build_servers(campaign, env)
    current = None
    failures = 0
    attempted = 0
    control = Control(log_dir, path.stem)
    if control.pause_request():
        print("[campaign] removing a pause request left from an earlier run of this campaign")
        control.remove(control.pause)
    control.write(control.runner, {"pid": os.getpid(), "started": dt.datetime.now(dt.timezone.utc).isoformat()})

    def pausable_sleep(seconds: float) -> bool:
        """Sleep; True as soon as a pause is requested."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if control.pause_request():
                return True
            time.sleep(min(PAUSE_POLL_SEC, max(0.0, end - time.monotonic())))
        return bool(control.pause_request())

    def wait_while_paused(log) -> None:
        nonlocal current
        request = control.pause_request()
        if not request:
            return
        if current is not None:
            current.stop()  # free the GPUs for whoever paused us
            current = None
        reservation.pause(request.get("by", ""), request.get("reason", ""))
        print(f"[campaign] paused by {request.get('by')}: {request.get('reason') or 'no reason given'}; "
              f"waiting for `pai-campaign resume {path}`")
        log.write(json.dumps({"event": "paused", **request}) + "\n"); log.flush()
        while control.pause_request():
            time.sleep(PAUSE_POLL_SEC)
        announced = False
        while True:
            busy = daq_busy(campaign, env)
            if not busy:
                break
            if not announced:
                print(f"[campaign] resume requested; waiting for {busy} to finish")
                announced = True
            time.sleep(PAUSE_POLL_SEC)
        reservation.resume()
        log.write(json.dumps({"event": "resumed", "at": dt.datetime.now(dt.timezone.utc).isoformat()}) + "\n")
        log.flush()
        if campaign["cooldown_sec"]:
            print(f"[campaign] resumed; cooldown {campaign['cooldown_sec']} s before the next run")
            if pausable_sleep(float(campaign["cooldown_sec"])):
                wait_while_paused(log)

    queue = list(plan)
    with open(log_path, "a") as log:
        try:
            while queue:
                run = queue.pop(0)
                if control.pause_request():
                    wait_while_paused(log)
                attempted += 1
                if attempted > 1 and not reservation.set(remaining_seconds(campaign, [run] + queue),
                                                         reserved_gpus(campaign, plan)):
                    print("[campaign] lost the machine reservation; stopping")
                    failures += 1
                    break
                if campaign.get("reclaim_verified_spool"):
                    from .housekeeping import reclaim_spools
                    try:
                        reclaim_spools(done.values())
                    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
                        # Housekeeping only: the data is verified on the archive and complete
                        # on the host. The VM's own space check refuses a run that won't fit.
                        print(f"[campaign] WARNING: verified spool cleanup failed ({exc}); "
                              "continuing, retried before the next run")
                    for previous in done.values():
                        if previous.get("spool_reclaimed") and not previous.get("_reclamation_logged"):
                            log.write(json.dumps({k:v for k,v in previous.items() if not k.startswith("_")}) + "\n")
                            log.flush(); previous["_reclamation_logged"] = True
                wanted = servers.get(run["server"]) if run.get("server") else None
                if current is not None and current is not wanted:
                    current.stop()
                    current = None
                if wanted is not None and current is None:
                    try:
                        wanted.start(log_dir / "servers")
                    except RuntimeError as exc:
                        print(f"[campaign] {exc}; skipping {run['name']}")
                        log.write(json.dumps({"name": run["name"], "exit": -1, "error": str(exc),
                                              "ended": dt.datetime.now(dt.timezone.utc).isoformat()}) + "\n")
                        failures += 1
                        if campaign.get("stop_on_failure"):
                            print("[campaign] server startup failed; stopping campaign")
                            break
                        continue
                    current = wanted
                session = None
                run_env = env
                if run.get("gpu_index") is not None and not campaign.get("research_assets"):
                    # Plain campaigns: this run's own GPUs (research runs use gpu_indices).
                    run_env = dict(env, CUDA_VISIBLE_DEVICES=cuda_devices(run["gpu_index"]))
                if run.get("server"):
                    run_env = dict(run_env, PAI_SERVER_LAYOUT=json.dumps(
                        server_layout(run["server"], campaign["servers"][run["server"]])))
                try:
                    if campaign.get("research_assets"):
                        from .research import Session, mapped_gpus
                        rows = mapped_gpus(campaign["gpu_map"], run["gpu_indices"])
                        run_env = dict(run_env, CUDA_VISIBLE_DEVICES=",".join(row["uuid"] for row in rows),
                                       PAI_GPU_ASSIGNMENT=json.dumps(rows),
                                       PAI_RESEARCH_FINGERPRINT=run["_fingerprint"],
                                       PAI_RESEARCH_ASSETS=campaign["research_assets"],
                                       PAI_RESEARCH_PURPOSE=run.get("purpose", ""))
                        if run.get("research"):
                            session = Session(campaign, run, log_dir)
                            run["_prepared_workload"] = session.workload()
                    run["_pause_file"] = str(control.pause)
                    end = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=float(run["workload_seconds"]))
                           ).isoformat(timespec="seconds") if run.get("workload_seconds") else None
                    control.write(control.current, {"name": run["name"], "expected_end": end,
                                                    "started": dt.datetime.now(dt.timezone.utc).isoformat()})
                    rec = run_one(campaign, run, run_env, log)
                except (RuntimeError, OSError, ValueError) as exc:
                    rec = {"name": run["name"], "exit": 1, "error": str(exc), "acquisition_status": "not_started"}
                    log.write(json.dumps(rec) + "\n"); log.flush()
                    print(f"[campaign] preparation failed: {exc}")
                finally:
                    if session is not None: session.close()
                    run.pop("_prepared_workload", None)
                    run.pop("_pause_file", None)
                    control.remove(control.current)
                done[run["name"]] = rec
                if rec.get("stopped_for_pause"):
                    # Not a failure: redo it from the start once the campaign resumes.
                    attempted -= 1
                    queue.insert(0, run)
                    wait_while_paused(log)
                    continue
                if rec["exit"] != 0:
                    failures += 1
                    if rec["exit"] == 130 or campaign.get("stop_on_failure") or (
                        campaign.get("stop_on_acquisition_error") and rec.get("acquisition_status") != "completed"
                    ):
                        print("[campaign] measurement or workload failed; stopping campaign")
                        break
                if queue and campaign["cooldown_sec"]:
                    print(f"[campaign] cooldown {campaign['cooldown_sec']} s")
                    if pausable_sleep(float(campaign["cooldown_sec"])):
                        wait_while_paused(log)
        except KeyboardInterrupt:
            print("\n[campaign] interrupted; the current run was asked to stop. Rerun to resume.")
            failures += 1
        finally:
            if current is not None:
                current.stop()
            reservation.clear()
            control.remove(control.runner)
            control.remove(control.current)
    print(f"[campaign] done: {attempted - failures}/{attempted} attempted succeeded; {len(plan) - attempted} not attempted; log {log_path}")
    return 0 if failures == 0 else 2


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run (or resume) a campaign")
    r.add_argument("campaign", help="campaign .yaml/.json")
    r.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    r.add_argument("--only", help="comma-separated run names to include")
    stage = r.add_mutually_exclusive_group()
    stage.add_argument("--stage", help="select one named duration stage, e.g. 1m or 30m")
    stage.add_argument("--all-stages", action="store_true",
                       help="explicitly run every remaining stage instead of stopping after one")
    r.add_argument("--rerun", action="store_true", help="redo runs that already succeeded")
    r.add_argument("--trust-previous", action="store_true",
                   help="research campaigns: count successes logged before the fingerprint was narrowed "
                        "(fingerprint v1) as done; use once after upgrading, when only non-measurement code changed")
    r.add_argument("--log-dir", help="where the campaign log and server logs go (default: $PAI_CAMPAIGN_LOGS, "
                                     "else beside the campaign file if writable, else ~/.pai/campaigns)")
    r.set_defaults(func=cmd_run)
    pz = sub.add_parser("pause", help="pause a running campaign after its current run (or --now)")
    pz.add_argument("campaign", help="campaign .yaml/.json (the same file it was started with)")
    pz.add_argument("--reason", help="shown by `pai status` and the login banner")
    pz.add_argument("--now", action="store_true", help="stop the current run now (it is redone after resume)")
    pz.add_argument("--yes", action="store_true", help="with --now: confirm losing the current run")
    pz.add_argument("--log-dir", help="as for run")
    pz.set_defaults(func=cmd_pause)
    rz = sub.add_parser("resume", help="let a paused campaign continue")
    rz.add_argument("campaign", help="campaign .yaml/.json")
    rz.add_argument("--log-dir", help="as for run")
    rz.set_defaults(func=cmd_resume)
    args = p.parse_args(argv)
    old_handlers = {}
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    import threading
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name) and threading.current_thread() is threading.main_thread():
            sig = getattr(signal, name)
            old_handlers[sig] = signal.signal(sig, interrupted)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        return 130
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    sys.exit(main())
