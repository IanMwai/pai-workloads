#!/usr/bin/env bash
# Start the next ramp stage in systemd, outside the SSH terminal's lifetime.
set -euo pipefail
campaign=/opt/pai/pai-workloads/campaigns/gamma2-ramp.yaml
if [[ ! -f "$campaign" ]]; then
    echo "Missing campaign: $campaign" >&2
    exit 1
fi
# A stable unit name prevents starting a second ramp while this one is active.
sudo systemd-run --unit=pai-gamma2-ramp --collect \
    --uid="$(id -un)" \
    --working-directory=/opt/pai/pai-workloads \
    --property=KillMode=control-group \
    --property=TimeoutStopSec=120 \
    --setenv=PAI_CAMPAIGN_LOGS=/srv/pai/output/.pai/campaigns \
    --setenv=PYTHONUNBUFFERED=1 \
    /usr/local/bin/pai-campaign run "$campaign"
echo 'Follow progress: sudo journalctl -fu pai-gamma2-ramp'
echo 'Stop this stage: sudo systemctl stop pai-gamma2-ramp'
