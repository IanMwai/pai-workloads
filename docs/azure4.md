# Azure traces on four GPUs

The Azure 2024 traces were recorded from a fleet. Replayed at their recorded
rate against one Titan RTX (conversation averages 65 requests/s and peaks at
83, code 16 and 24), the queue never drains, the 120 s drain allowance fails
the run, and the power trace is flat saturation rather than the traffic's
shape. `campaigns/gamma2-azure4.yaml` serves them with four vLLM servers, one
per GPU, all four measured.

## Why four servers, not one data-parallel server

vLLM's `--data-parallel-size 4` puts a model copy on each card behind one URL,
but its internal routing does not reliably tell the client which card served
a request. With four servers the client chooses the card and writes it into
the request log (`server`, `server_url`), so every request can be matched to
the power trace of the GPU that served it. Tensor parallelism is the wrong
tool: the model fits on one card and there is no NVLink.

## Layout

| server | GPU (NVIDIA index) | port |
| --- | --- | --- |
| `qwen7b_x4[0]` | 0 | 8001 |
| `qwen7b_x4[1]` | 1 | 8002 |
| `qwen7b_x4[2]` | 2 | 8003 |
| `qwen7b_x4[3]` | 3 | 8004 |

Each server sees only its own GPU (`CUDA_VISIBLE_DEVICES` is that GPU's UUID
from the verified GPU map). `nhpp-load` gets four `--url` flags, routes each
arrival to the least-loaded server and caps each at `--max-inflight 4`
(16 in flight in total). `meta.json` records `server_urls`, `server_layout`
(URL, GPU and port per server), `routing`, `max_inflight_per_server` and
`max_inflight_total`.

## Calibrate, then collect

The campaign has two stages and runs one per invocation:

1. **calibrate** (test runs, kept local): the busiest hour of day 1, code at
   scale 1.0 and conversation at 0.3, 0.4 and 0.5.
2. **collect**: the busiest six hours, code at scale 1 and conversation at the
   largest scale that kept up.

A scale kept up if requests were sent when planned. For each calibration run:

```bash
python3 - <<'PY' /srv/pai/output/test/g2_azure4_calib_conv_s0.4_*/workload/nhpp_requests_*.jsonl
import json, statistics, sys
rows = [json.loads(s) for s in open(sys.argv[1]) if '"queued_s"' in s]
q = sorted(r["queued_s"] for r in rows)
print(len(rows), "requests; queued_s median %.2f  p99 %.2f  max %.2f"
      % (statistics.median(q), q[int(.99 * (len(q) - 1))], q[-1]))
print("errors:", sum(r["status"] != "ok" for r in rows))
PY
```

Take the largest conversation scale with p99 `queued_s` under a second and no
errors. Set `--rate-scale` (and the `--plan-cache` file name) on
`g2_azure4_v1_conv_busy6h_d1` to it, then start the campaign again for the
collect stage. If code at scale 1.0 also queued, the four cards cannot serve
it at full rate; lower its scale the same way and note it.

```bash
pai-campaign run /opt/pai/pai-workloads/campaigns/gamma2-azure4.yaml --dry-run
pai-campaign run /opt/pai/pai-workloads/campaigns/gamma2-azure4.yaml    # calibrate
pai-campaign run /opt/pai/pai-workloads/campaigns/gamma2-azure4.yaml    # collect
```
