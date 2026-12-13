"""What a campaign run's resume fingerprint covers, and the code version.

`pai-campaign` skips a run that already succeeded with the same fingerprint.
The fingerprint covers what changes the measurement or the work done during
it: the run's definition, the servers, the sealed assets, the GPU-to-DAQ
mapping, the acquisition config, and the source of the modules that acquire
and process samples or generate the load. CLI, archiving, listing, cleanup
and messaging code are left out, so fixing them does not make a campaign redo
finished runs. Every run's manifest still records the exact commits of both
repos (``software`` in the manifest, ``workload_version`` from
``PAI_WORKLOAD_VERSION``), so provenance is complete either way.

Version 1 hashed every ``.py`` file in both packages. Records written with it
carry no ``fingerprint_version``; `pai-campaign run --trust-previous` accepts
their successes once, after an upgrade.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from .research_assets import digest

FINGERPRINT_VERSION = 2

# paihardware-gamma2/gpu_power_monitor: acquisition, sample processing, the
# DAQ and NVML readers, chunk writing, and the acquisition config schema.
MEASUREMENT_MODULES = (
    "acquisition.py", "chunks.py", "config.py", "daq.py", "logging_writer.py", "processing.py", "remote.py",
)
# pai_workloads: the actors and load generators that run during a measurement.
WORKLOAD_MODULES = (
    "burn.py", "nhpp_load.py", "research.py", "research_assets.py", "research_tasks.py", "traces.py",
)


def _sources(folder: Path, names) -> dict[str, str | None]:
    return {name: (digest(folder / name) if (folder / name).exists() else None) for name in names}


def fingerprint(campaign: dict, run: dict) -> str:
    config = Path(campaign['pipeline']) / 'configs' / run['config']
    data = {
        'fingerprint_version': FINGERPRINT_VERSION,
        'run': {k: v for k, v in run.items() if not k.startswith('_')},
        'servers': campaign['servers'],
        'assets': digest(Path(campaign['research_assets']) / 'assets.lock.json'),
        'mapping': digest(campaign['gpu_map']),
        'acquisition_config': digest(config),
        'workload_sources': _sources(Path(__file__).parent, WORKLOAD_MODULES),
        'measurement_sources': _sources(Path(campaign['pipeline']) / 'gpu_power_monitor', MEASUREMENT_MODULES),
    }
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def workload_version() -> str:
    """Git commit of this checkout (``+dirty`` with local edits), else the package version."""
    repo = Path(__file__).resolve().parent.parent
    try:
        commit = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'], capture_output=True,
                                text=True, timeout=5)
        if commit.returncode == 0 and commit.stdout.strip():
            dirty = subprocess.run(['git', '-C', str(repo), 'status', '--porcelain', '--untracked-files=no'],
                                   capture_output=True, text=True, timeout=5)
            return commit.stdout.strip() + ('+dirty' if dirty.stdout.strip() else '')
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        from importlib.metadata import version
        return 'pai-workloads ' + version('pai-workloads')
    except Exception:
        return 'unknown'
