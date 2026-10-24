#!/usr/bin/env bash
# Explicit launch only: this script is never invoked by setup or an existing ramp.
set -euo pipefail
if systemctl is-active --quiet pai-gamma2-ramp; then
    echo 'The ramp is still active. Wait for it to finish before starting research.' >&2
    exit 1
fi
sudo systemd-run --unit=pai-gamma2-research --collect \
    --uid="$(id -un)" \
    --working-directory=/opt/pai/pai-workloads \
    --property=KillMode=control-group \
    --property=UMask=0002 \
    --property=TimeoutStopSec=180 \
    --setenv=PAI_CAMPAIGN_LOGS=/srv/pai/output/.pai/campaigns \
    --setenv=PYTHONUNBUFFERED=1 \
    /usr/local/bin/pai-campaign run \
    /opt/pai/pai-workloads/campaigns/gamma2-research.yaml "$@"
echo 'Follow progress: sudo journalctl -fu pai-gamma2-research'
echo 'Stop collection: sudo systemctl stop pai-gamma2-research'
