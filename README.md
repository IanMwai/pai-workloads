# GPU Workloads for Power Measurements

Use this project to give a GPU work to do while `pai` measures its power.
It includes synthetic load, inference requests that follow a daily pattern,
and requests scheduled from production traces. The measurement pipeline
handles acquisition and archiving; this repo controls the workload.

```bash
pai hardware --name <run_name> -- <workload_command>
```

`pai` gives the workload `PAI_RUN_DIR` and `PAI_RUN_ID`. Request logs and
`workload/meta.json` written there travel with the power measurement.

## Install or Update

Python 3.9 or newer is required. The request generator uses the standard
library; campaign YAML files need PyYAML. Install in a virtual environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
```

On the shared Gamma 2 installation, use the service account to update:

```bash
cd /opt/pai/pai-workloads
sudo -u pai -H git pull --ff-only
sudo -u pai -H .venv/bin/python -m pip install -e .
```

The burn workload also needs PyTorch. Gamma 2 runs it in the vLLM environment,
which needs this package installed too:

```bash
sudo /opt/vllm/bin/python -m pip install -e /opt/pai/pai-workloads
```

Updating these files does not change a campaign already running in memory.
Finish or cleanly stop that campaign before switching configurations. The
commands below do not need a Windows setup change.

## Build Up From One Minute to a Day

Start with `campaigns/gamma2-ramp.yaml` before attempting the production
traces. It uses a controlled inference load on GPU2 with Qwen2.5-7B, roughly
256-token synthetic prompts and 128-token outputs. The Poisson arrival rate
is held at 0.2 requests/second (12 requests/minute on average), with up to
four HTTP requests in flight. This isolates acquisition stability from the
large trace files and their much higher traffic rates.

The duration ladder is:

**1 minute → 5 minutes → 10 minutes → 30 minutes → 1 hour → 3 hours →
6 hours → 12 hours → 24 hours.**

Each stage is a separately named measurement. The software waits through the
requested workload window and then drains pending requests; model startup,
acquisition setup, request draining, and finalization add wall time. These
are observation durations, not time-compressed profiles. No trace scan is
needed for this campaign.

On Gamma 2, first stop any previous campaign cleanly and install the updated
measurement package on both the Linux host and Windows VM. This ramp relies
on the acquisition failure-reporting fixes. Do not update a live campaign's
files halfway through a measurement.

For runs that must survive closing SSH, use the service launcher after updating
both machines:

```bash
bash /opt/pai/pai-workloads/deploy/run-gamma2-ramp-service.sh
sudo journalctl -fu pai-gamma2-ramp
```

The service runs as your current Linux user, collects one stage, and exits.
Closing the log viewer or SSH connection does not stop it. Stop the service
with `sudo systemctl stop pai-gamma2-ramp`. The Windows supervisor also stops
acquisition if the controller disappears. Do not launch a second campaign
from another terminal while a measurement is active.

The campaign forwards `workload_seconds` to `pai hardware`. The workload's
drain allowance is two minutes and the VM acquisition allowance is ten minutes
beyond the requested window. Finalization and verified export have separate
finite limits. Writer/storage errors, interruption, and an unverified export
cannot count as a successful stage. Check Windows-local spool space before
long runs; the hardware README links the full supervision and recovery guide.

The following foreground command is useful while watching a short test:

Run from the workloads directory:

```bash
cd /opt/pai/pai-workloads
pai-campaign run campaigns/gamma2-ramp.yaml --dry-run
pai-campaign run campaigns/gamma2-ramp.yaml
```

The first invocation collects **only the 1-minute stage**, then exits. Check
`pai runs list`, the run manifest, request errors/queue delay, sample coverage,
and archive status. Run the same command again to collect the next unfinished
stage. Completed stages are skipped only when their local manifest confirms
success. Failed stages are retried; a missing local manifest also means
completion cannot be confirmed. Use the same log directory each time.

To inspect or repeat a specific stage:

```bash
pai-campaign run campaigns/gamma2-ramp.yaml --stage 30m --dry-run
pai-campaign run campaigns/gamma2-ramp.yaml --stage 10m --rerun
```

A real `--stage 30m` run requires all earlier stages to have confirmed
successful manifests. A dry run may inspect any stage without satisfying
those prerequisites. The manifest is a completion check, not proof of
measurement quality; review the results before advancing.

If you deliberately want automatic progression through all remaining stages:

```bash
pai-campaign run campaigns/gamma2-ramp.yaml --all-stages
```

This bypasses the per-stage review pause but still runs the unfinished
stages in order and stops on a server, workload, or acquisition failure. It
waits ten minutes between stages. It is not the default; do not use it for
the initial hardware validation. After a successful controlled-load ladder,
validate production-trace traffic separately. A steady 0.2 requests/second
run does not establish that the GPU can sustain the Azure traces at full rate.

## Choose an Inference Workload

Use the sinusoid when you want a controlled daily load. Requests are generated
by a nonhomogeneous Poisson process, with the rate changing through the day:

```bash
nhpp-load --url http://127.0.0.1:8001/v1 \
  --model Qwen/Qwen2.5-7B-Instruct \
  --hours 24 --base-rate 0.1 --peak-rate 1 --dry-run
```

Remove `--dry-run` to send requests. Synthetic prompts target 256 tokens
approximately, and outputs default to 128 tokens. `--prompt-tokens` and
`--max-tokens` change those targets. The default peak hour is 14.

Use a trace when you want the recorded pattern of a production service.
Azure 2024 conversation/code CSVs and BurstGPT CSVs are supported:

```bash
nhpp-load --url http://127.0.0.1:8001/v1 \
  --model Qwen/Qwen2.5-7B-Instruct \
  --trace /srv/pai/traces/AzureLLMInferenceTrace_conv_1week.csv \
  --trace-mode replay --day 1 --hours 24 --context-tokens 4096 --dry-run
```

Several `--url` flags spread the requests over several servers, one per GPU,
each with its own `--max-inflight` cap. Each request in the log records
`server` and `server_url`, so it can be matched to the power trace of the GPU
that served it; `meta.json` records the URLs, routing and total concurrency.
`--routing least-loaded` (default) sends an arrival to the server with the
fewest unfinished requests; `round-robin` gives every rerun the same
assignment. See [docs/azure4.md](docs/azure4.md) for the four-GPU Azure runs.

`--trace-format auto` recognizes the columns. Use `azure` or `burstgpt` to
require a particular format. Azure uses calendar timestamps; offset-bearing
timestamps are normalized to UTC, while timestamps without a timezone keep
the source clock. BurstGPT uses seconds from the first day's midnight and
is labeled as relative local time. `--day 0` means the first day and
`--day 1` the second. BurstGPT keeps its original day-zero origin even if the
first observed request is later.

### Recorded Times or Poisson Resampling

With `--trace-mode replay` (the trace default), each request keeps its
recorded offset and its own input/output token-length pair. Simultaneous
requests remain simultaneous in the plan. A busy server can delay actual
sending; the log records the planned time, actual send time, and queue delay.
`--max-inflight` limits concurrent HTTP requests and defaults to 64. If traffic
exceeds capacity, the pending queue grows rather than silently dropping requests.

`--trace-mode poisson` keeps the earlier behavior: count requests in each
minute, generate new Poisson arrivals at those rates, and independently sample
recorded token-length pairs. It is a trace-derived synthetic workload, not a
replay of the original timestamps.

Both modes hold the entire requested window, including leading and trailing
quiet periods, then wait for outstanding requests to finish. The window starts
at the selected day's midnight. The short 2023 Azure conversation file only
has observations around hours 18–19; blank hours mean no observations, not
proof that the original service was idle. `--require-full-window` rejects a
file unless its earliest and latest observations bracket the selected window.
Even a passing span check cannot establish continuous observation coverage.

### Traffic Scaling and Time Compression

Trace runs default to `--rate-scale 1`: use every successful source request
in the window. This is 100% of the recorded traffic, not 100% GPU utilization.

| Setting | What Changes |
| --- | --- |
| `--rate-scale 0.05` | Select each source request with 5% probability. Counts vary with the seed. Empty periods remain empty. |
| `--rate-scale 1` | Send every source request once, preserving its offset and length pair. |
| `--rate-scale 2.5` | Send two copies of each request, plus a third with 50% probability, at the same recorded offset. Copies have independent synthetic content. |
| `--compress 12` | Run a 24-hour experiment in two wall-clock hours. Request counts stay the same; offsets and the observation window shrink by twelve. |

Sampling and replication are reproducible with `--seed`. Fractional scaling
rules above describe replay; Poisson mode multiplies the per-minute rate
before generating arrivals. Rates above one create synthetic replicated
traffic and are labeled that way. No automatic capacity calibration is done.
A full production trace can overload a single GPU; inspect the plan and test
a short run before committing to a day.

### Token Lengths and Clipping

Trace runs do not silently cap outputs at 128 tokens. `--max-tokens`, if
supplied, is an explicit output cap. After that cap, requests that exceed
`--context-tokens` are reduced proportionally to fit, with at least one input
and one output token. The campaign uses 4096, matching its vLLM context limit.
For example, a 6,000-input / 2,000-output pair becomes 3,072 / 1,024.

Before the timed window, trace runs call vLLM's `/tokenize` endpoint to get
valid model token IDs. They build independent synthetic prompts of the
submitted length and send them to `/v1/completions` with `ignore_eos`.
A server without `/tokenize` fails with an explicit error. Sinusoidal runs
continue to use `/v1/chat/completions` with synthetic text.

These are size-and-arrival experiments on the selected model. They do not
reproduce the original prompts, original models, sessions, or cache reuse.
Random synthetic content reduces shared prefixes but does not guarantee zero
cache hits. Trace token counts also come from the source service's tokenizer;
matching their counts on Qwen does not reproduce their original semantics.

Every request log retains original and submitted sizes, clipping reasons,
source data-row index, timestamp, and available source model/session labels.
Returned server usage is recorded separately. Zero-output rows represent
recorded failures and are excluded with a count; malformed rows fail with
the filename and CSV line number rather than being silently skipped.

## Download the Longer Traces

Keep source files unchanged under `/srv/pai/traces/`. The commands use the
Azure `dataset-llm-2024` release and BurstGPT `v2.0` successful-request file.
Each planned run records the file's SHA-256 checksum. Keep the source URL
and release name with the downloaded file for provenance.

- [Azure 2024 description and citation](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md)
- [BurstGPT v2.0 release and citation](https://github.com/HPMLL/BurstGPT/releases/tag/v2.0)

On Gamma 2:

```bash
sudo -u pai mkdir -p /srv/pai/traces

sudo -u pai curl -fL --retry 3 \
  https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_conv_1week.csv \
  -o /srv/pai/traces/AzureLLMInferenceTrace_conv_1week.csv

sudo -u pai curl -fL --retry 3 \
  https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv \
  -o /srv/pai/traces/AzureLLMInferenceTrace_code_1week.csv

sudo -u pai curl -fL --retry 3 \
  https://github.com/HPMLL/BurstGPT/releases/download/v2.0/BurstGPT_without_fails_1.csv \
  -o /srv/pai/traces/BurstGPT_without_fails_1_v2.0.csv
```

No dataset files are bundled in this repository. The short Azure 2023 file
used by the older campaign is a separate download; the new trace campaign
uses the three files above.

## Check Before a Long Collection

First run the offline campaign preflight:

```bash
cd /opt/pai/pai-workloads
pai-campaign run campaigns/gamma2-traces.yaml --dry-run
```

This prints each selected trace's hourly counts, observed span, token
summaries, expected clipping, and file checksum. It scans every selected
trace before starting any server or measurement, including on a real launch.
Day 1 is an interior-day default; preflight refuses files whose observations
do not span that full calendar window. Check the hourly distribution rather
than assuming every hour has traffic. A resume checks only unfinished runs;
use `--rerun --dry-run` if you want to inspect all of them again. Old log
entries with exit 0 but an errored manifest are not skipped. Missing or
unreadable manifests cannot confirm success, so use `--only` to control which
runs are retried if completed local copies have been removed.

Then test the vLLM server on GPU2 in one shell:

```bash
CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen2.5-7B-Instruct \
  --dtype half --max-model-len 4096 --port 8001
```

After it says `Application startup complete`, send a short token-ID request
from another shell. This checks both endpoints the replay uses:

```bash
/opt/pai/pai-workloads/.venv/bin/python - <<'PY'
from pai_workloads.nhpp_load import post_json
base = 'http://127.0.0.1:8001'
model = 'Qwen/Qwen2.5-7B-Instruct'
tokens = post_json(base + '/tokenize', {
    'model': model, 'prompt': 'A short GPU power measurement test.',
    'add_special_tokens': False,
}, 30)['tokens']
result = post_json(base + '/v1/completions', {
    'model': model, 'prompt': tokens, 'max_tokens': 16,
    'ignore_eos': True, 'add_special_tokens': False,
}, 60)
print(result)
assert result.get('choices') and not result.get('error')
assert result['usage']['prompt_tokens'] == len(tokens)
print('Token-ID request passed')
PY
```

Do not start an unattended campaign until the offline preflight and this
server test pass. Stop the manual server with `Ctrl+C` afterward, so the
campaign can manage its own server and the idle baseline remains idle.

## Run or Resume a Campaign

`campaigns/gamma2-week1.yaml` keeps the original baseline, burn, and sinusoidal
runs. Its short Azure example explicitly uses day 0, 5% Poisson resampling,
and a 128-output-token cap for comparison with the earlier workload.

`campaigns/gamma2-traces.yaml` is separate: Azure 2024 conversation, Azure 2024
code, and BurstGPT, each over day 1 for 24 hours at full rate, with a ten-minute
cooldown. All use GPU index 1 (GPU2), Qwen2.5-7B, and distinct run names. The
new campaign log cannot accidentally skip runs from the week-one campaign.

A campaign starts the model server when required, waits for it to answer,
and calls `pai hardware` for each workload. It waits for acquisition to finish;
it does **not** wait for archive verification. Check archive access separately
with `pai archive status <run>` before a long collection. The runner records the exit status and checks the measurement manifest.
A zero process exit code with an errored or unfinished manifest is a failure.
The trace campaign sets `stop_on_acquisition_error: true` so a broken or
unverified acquisition stops the campaign; ordinary campaigns still continue
after failures unless they enable this setting. Rerunning the same campaign
skips a run only when its log reports success and its local manifest confirms
completion without a workload failure; a reboot does not
automatically restart it. Use `--only name1,name2` to select runs and
`--rerun` only when you intend to repeat completed ones. The ramp campaign
also supports `--stage 1m` (or another duration) and `--all-stages`.

After the checks above:

```bash
mkdir -p "$HOME/.pai/campaigns"
nohup env PYTHONUNBUFFERED=1 pai-campaign run \
  /opt/pai/pai-workloads/campaigns/gamma2-traces.yaml \
  > "$HOME/.pai/campaigns/gamma2-traces.out" 2>&1 < /dev/null &
tail -f "$HOME/.pai/campaigns/gamma2-traces.out"
```

While it runs, a campaign reserves the machine through `pai reserve` (shown
by `pai status` and the gamma2 login banner, refreshed before every run,
cleared at the end, and lapsing by itself if the campaign dies). Other
people's `pai hardware` refuses during it unless given `--during-campaign`;
the campaign's own runs carry the token. Older pipelines without
`pai reserve` only get a warning.

Spool cleanup between runs (`reclaim_verified_spool: true`) is housekeeping:
a failure is printed as a warning and retried before the next run, never a
reason to stop. Every run gets `PAI_WORKLOAD_VERSION` (this repo's commit),
which `pai` records in the manifest.

A server entry with `instances: N` and N `gpu_indices` starts N servers on
ports `base_port`, `base_port+1`, ..., each pinned to its own GPU (`{port}` and
`{gpu}` in `command` and `url`); `{server.url_flags}` in the workload becomes
`--url ... --url ...`.

### Pausing a campaign for a short run

Campaign runs last hours, so someone who needs the DAQ briefly pauses the
campaign instead of stopping it:

```bash
pai-campaign pause /opt/pai/pai-workloads/campaigns/gamma2-azure4.yaml --reason "20-minute wiring check"
pai status                      # shows the run in progress and when it should end, then "paused by ..."
# ... your short run ...
pai-campaign resume /opt/pai/pai-workloads/campaigns/gamma2-azure4.yaml
```

The campaign finishes its current run first, then stops its servers (the GPUs
are free) and marks its reservation paused, which blocks nobody. On resume it
waits for any measurement still holding the DAQ, takes the reservation back,
cools down and continues with the next run. Nobody needs to restart the
service.

`pause --now` stops the current run instead. It first says how many hours
would be lost and needs `--yes`. The stopped run keeps its data as a partial
run and is redone from the start after resume, so for a 24-hour run it is
usually better to wait: `pai status` shows when the run should end.

`Ctrl+C` exits `tail` without stopping the campaign. Structured campaign and
server logs go to `--log-dir`, then `$PAI_CAMPAIGN_LOGS` (the shared Gamma 2
folder), then beside the campaign if writable, otherwise `~/.pai/campaigns/`.
Request logs go inside each measurement's `workload/` folder. Metadata includes
the source checksum, format, window, replay mode, scale, counts, clipping
summary, and seed. Compare planned and actual send times when the server queues.

## Characterization With `burn`

The burn workload uses PyTorch on the cards given by `--devices` (nvidia-smi
numbering; default 0). It writes `meta.json` and `burn_phases.jsonl` with
every phase's devices, duty and power limit, so the power trace can be matched
to each phase.

| pattern | what it does |
| --- | --- |
| `step`, `sustained`, `burst` | full load on/off, as before |
| `staircase` | each card alone in turn, then all of them: per-card PCIe-slot estimates, a measured check of the GPU-to-DAQ wiring (one channel rises, three stay flat) and crosstalk |
| `levels --levels 0.25,0.5,0.75,1` | load at several duty cycles, for calibration points between idle and the power cap |
| `levels --power-limits 160,200,240,280` | full load under several `nvidia-smi -pl` limits; needs root or passwordless sudo, checks before loading and restores the original limits at the end |

`--dtype float32` (with `--size 4096` for a usable duty cycle) separates fp16
from fp32 below the cap; `--lead-in 60` starts with a minute of idle.

**On gamma2** everything runs from one campaign, measured on all four channels:

```bash
pai-campaign run campaigns/gamma2-burn-cal.yaml --dry-run
pai-campaign run campaigns/gamma2-burn-cal.yaml
```

A plain campaign's run can set its own `gpu_index` (`"0,1,2,3"` here); the
campaign-wide `gpu_index` still applies to the others.

**On gamma (lab PC in 3.102)** the DAQ and the GPUs are on different machines,
so start the recording on the lab PC first, with all channels and enough time
for the whole plan plus a margin, then start burn on gamma over SSH:

```powershell
pai hardware --name burn_staircase_fp16 --duration-sec 1020
```

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID python -m pai_workloads.burn --pattern staircase \
  --devices 0,1,2,3 --hold 120 --gap 60 --lead-in 60 --dtype float16 \
  > burn_staircase_fp16.log 2>&1
```

burn's phase log then carries gamma's clock and the DAQ the lab PC's, so line
them up by the first load edge after the lead-in rather than by timestamps,
and copy `burn_phases.jsonl` into the run folder's `workload/` before
archiving.

## Testing and Adding Workloads

Run `python -m pytest tests`. Tests use small synthetic CSVs and mocked
servers/clocks, so they do not need GPUs, the DAQ, or a day of wall time.
New workloads should support a no-hardware dry run and keep their logs
under `$PAI_RUN_DIR/workload/` when launched through `pai`.

## Collect a broader research dataset

After the 12-hour ramp passes, `campaigns/gamma2-research.yaml` collects useful text, retrieval, vision, training and electricity forecasting workloads, followed by production trace replay and mixed services. The schedule spans about five days before preparation, finalization and transfer time. It records only the GPUs assigned to each run and saves data for later analysis; it does not generate a report.

Follow [the research collection workflow](docs/gamma2-research.md) for the separate environment, pinned assets, physical GPU-to-DAQ mapping, calibration and short live checks. Start collection explicitly with `deploy/run-gamma2-research-service.sh` after those checks pass. Restarting that service resumes completed experiment definitions; it stops on a failed workload or measurement.
