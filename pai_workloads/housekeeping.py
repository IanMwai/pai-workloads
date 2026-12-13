"""Between-run housekeeping for campaigns: reclaiming verified VM spool copies.

Not part of the resume fingerprint (see provenance.py): nothing here changes
what a run measures. A failure here is reported and retried before the next
run; it never stops a campaign, because the data is already verified on the
archive and complete on the host.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

STATUS_TIMEOUT_SEC = 120
# `pai runs prune-spool` re-hashes every chunk on both sides (and gives the VM
# 30 minutes itself); keep this above that.
PRUNE_TIMEOUT_SEC = 2000


class CleanupFailed(RuntimeError):
    """Some verified runs could not be reclaimed; the message lists them."""


def reclaim_spools(records):
    """Reclaim the VM spool of every completed, archived-and-verified run.

    The VM independently rechecks process ownership and both data copies.
    Each run is tried on its own; failures are collected and raised together
    after the others were attempted.
    """
    problems = []
    for record in records:
        directory = record.get('run_dir')
        if not directory or record.get('spool_reclaimed'):
            continue
        path = Path(directory) / 'manifest.json'
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text())
            if data.get('status') != 'completed':
                continue
            if data.get('archive_status') == 'transfer_pending':
                subprocess.run(['pai', 'archive', 'status', directory], check=True, timeout=STATUS_TIMEOUT_SEC)
                data = json.loads(path.read_text())
            if data.get('archive_status') == 'archived_verified':
                subprocess.run(['pai', 'runs', 'prune-spool', directory], check=True, timeout=PRUNE_TIMEOUT_SEC)
                record['spool_reclaimed'] = True
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            problems.append(f"{Path(directory).name}: {exc}")
    if problems:
        raise CleanupFailed('; '.join(problems))
