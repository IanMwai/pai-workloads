# Gamma 2 research collection

This campaign collects power data for different kinds of AI work: answering questions, summarizing bills, writing code, retrieving passages, recognizing images, training models, and forecasting electricity demand. Short controlled runs help explain transitions. Longer runs show how those patterns combine over time.

The schedule has 115 runs: about 104 hours of measurement and 19 hours of cooldown. Downloads, model preparation, calibration, finalization and transfers add time. It runs once through the schedule and resumes unfinished work when restarted. Reports and research analysis can come later.

**Let the current 12-hour ramp finish before deploying or running this suite.** The research launcher does not replace, restart or advance the ramp.

## What gets collected

Each run names its assigned physical GPUs. Only their voltage/current DAQ pairs and corresponding NVML samples are collected. A single-GPU run uses one pair; a four-GPU run uses all four pairs. Idle gaps on an assigned GPU stay in the recording. NVIDIA index 1 and the DAQ label `GPU2` are different naming systems: verify the wiring rather than assuming the numbering matches.

`configs/research.yaml` records unsmoothed power, alongside the calibrated voltage and current samples. The existing default config stays unchanged. These shunts measure the tapped auxiliary power cables, not PCIe slot power or whole-server electricity. A 10 kHz sample rate does not establish the analog bandwidth of the measurement. NVML uses a different clock and power boundary; retain its raw timestamps and align the streams during analysis before making claims about millisecond differences.

Every run saves `workload/meta.json`, the asset lock, actor settings, and timed events. Useful text runs retain submitted token IDs, source IDs, reference answers and full server responses. Retrieval and vision runs retain predictions and references. Training retains losses, batch indices and final weights; checkpoint experiments also save periodic model and optimizer state. Forecasting retains predictions, targets and the train-only normalization parameters. No generated code is executed.

## The schedule

| Runs | Duration per condition | Why collect them? |
| --- | --- | --- |
| GPU idle, unloaded and Qwen resident | 30 minutes | Compare idle states with and without resident model weights. |
| Requests separated by 10 ms, 100 ms, 1 s or 10 s | 5 minutes | Observe transitions and actual completion-to-send gaps. Host scheduling adds jitter; the event log records actual times. |
| 128/512/2,048 input tokens × 32/128/1,024 output tokens | 5 minutes | Separate prompt processing from token generation. Synthetic content and exact token-ID prompt lengths. |
| SQuAD questions, BillSum summaries and MBPP code requests | 30 minutes at each load | Save useful inference outputs under low and busy traffic. |
| E5 passage retrieval, batches 1/16/64 | 15 minutes | Observe embedding and retrieval work. The candidate corpus is the first 2,048 pinned SQuAD validation rows; query IDs identify the full validation set. |
| ResNet-18 CIFAR-10 inference, batches 1/32/128 | 15 minutes | Observe batched image classification with a prepared classifier. |
| ResNet-18 training, batches 32/128 | Up to 20 epochs within a one-hour window | Observe training and its idle tail if the epochs finish early. |
| LSTM and Transformer electricity forecasting | Up to 20 epochs within a one-hour window | Predict the next 24 hours from seven days of hourly demand. Train on 2012, validate on 2013, test on 2014. |
| Training with and without five-minute checkpoints | 30 minutes | Observe periodic checkpoint interruptions. |
| Four-GPU synchronized, independent, staggered and mixed work | 45 minutes | Compare coincident bursts and overlapping useful jobs. |
| Azure 2024 conversation and code traces | Busiest six-hour window on day 1 | Replay a denser observed window without compressing time or changing traffic volume. |
| BurstGPT | 24 hours on day 1 | Retain a complete recorded day's arrivals and paired token lengths. |
| Mixed service | 24 hours | Combine text inference with cycling vision, retrieval and forecasting jobs. |

All short conditions and the 45-minute conditions use seeds 17, 29 and 41. The longer trace and mixed-service runs use seed 17. Independent four-GPU bursts vary their phase and gap timing; synchronized bursts share a scheduled start, but synchronization is software-based and actual start times are recorded.

Low and busy text traffic means 15% and 75% of measured four-client capacity for that input/output profile or task. It is not a percentage GPU utilization target. Calibration is a preparation step, not a measured power run. Production traces stay at their recorded rate, even if the client cannot keep up. Queue delay and failures remain in the logs; a request failure or drain beyond the hardware deadline fails the run.

Trace content is synthetic. Replay preserves recorded arrivals and input/output length pairs subject to the 4,096-token budget; it cannot reproduce the original text, model, sessions or cache reuse. Useful text tasks use their real dataset prompts. Oversized prompts retain the beginning and end; original length, submitted token IDs and source references expose that truncation. Prefix caching is disabled for this suite.

## Prepare after the ramp finishes

Update the Linux workload and hardware checkouts and the Windows hardware checkout. Do not rebuild or update the environments used by a running campaign.

Once the ramp finishes, stop any previously started Qwen server through its original terminal or service. The research suite needs the GPUs free and starts its own servers.

Use a separate environment for the new research dependencies so installing torchvision does not change the working vLLM installation:

```bash
cd /opt/pai/pai-workloads
sudo -u pai -H python3 -m venv .research-venv
sudo -u pai -H .research-venv/bin/python -m pip install -e '.[research]'
sudo install -d -o pai -g pai -m 2775 /srv/pai/research
sudo -u pai -H .research-venv/bin/pai-research prepare
```

Preparation downloads inputs and model snapshots, resolves Hugging Face commit revisions, checksums the prepared files and weights, and writes `/srv/pai/research/assets.lock.json`. Original CIFAR and electricity downloads remain under `originals/`; Hugging Face snapshots and dataset caches stay under `hf/`. The Qwen model path is `/srv/pai/research/models/qwen`. Retain the lock with any published dataset. Reusing an existing lock verifies the files; it does not silently fetch a newer release. A changed asset, task definition, GPU mapping or acquisition config invalidates research resume entries, and so does a change to the code that acquires or processes samples or generates load (`pai_workloads/provenance.py` lists the modules). Changes to the CLI, archiving, listing, cleanup or messages do not; every manifest records both repos' exact commits anyway.

The existing production CSV files stay under `/srv/pai/traces/`; follow the versioned trace download instructions in the main README. Do not replace them while collecting a campaign.

Confirm the physical wiring, then save the corresponding mapping. The following is an **example**, valid only if you verified that correspondence:

```bash
.research-venv/bin/pai-research map \
  --confirmed-wiring 0:GPU1,1:GPU2,2:GPU3,3:GPU4
```

This records GPU UUIDs and bus addresses. Preflight refuses a changed UUID at a mapped index. Never infer the wiring from a device number alone.

Prepare a CIFAR classifier on the assigned GPU, before collecting inference data:

```bash
CUDA_VISIBLE_DEVICES=1 .research-venv/bin/pai-research fit-vision
```

Start the pinned Qwen model for calibration, in its own terminal:

```bash
CUDA_VISIBLE_DEVICES=1 /opt/vllm/bin/vllm serve \
  /srv/pai/research/models/qwen \
  --served-model-name Qwen/Qwen2.5-7B-Instruct \
  --dtype half --max-model-len 4096 --no-enable-prefix-caching --port 8001
```

Wait for the API to be ready. In another terminal:

```bash
cd /opt/pai/pai-workloads
.research-venv/bin/pai-research calibrate --seconds 60
.research-venv/bin/pai-research seal
.research-venv/bin/pai-research verify
```

Calibration covers nine synthetic length pairs and the three useful text tasks. It takes at least 12 minutes, plus request draining and first-time prompt tokenization. Stop that calibration server with Ctrl+C afterward. The campaign starts and stops its own server so that unloaded baselines are meaningful. It refuses to begin while another GPU compute process is present.

## Check the suite before leaving it unattended

First validate the offline plan. The first pass scans the weekly trace files and can take minutes. It selects the busiest windows and saves replay plans with the source checksum; later uses verify the checksum and reuse the plan.

```bash
pai-campaign run /opt/pai/pai-workloads/campaigns/gamma2-research.yaml --dry-run
```

Then create and run a short test campaign. It prepares each workload family outside measurement and collects short windows to check the installed CUDA, models, VM config and selected telemetry together:

```bash
cd /opt/pai/pai-workloads
.research-venv/bin/pai-research smoke-plan \
  --output /srv/pai/research/smoke.json
pai-campaign run /srv/pai/research/smoke.json
```

These are local test runs, not research results. Check that acquisition completes, export verifies, the selected DAQ/NVML GPU matches, and each actor saves its outputs. A GPU-backed smoke test on Gamma 2 is required; the offline tests do not establish CUDA compatibility or measurement timing.

## Start collection

After the 12-hour ramp, preparation, offline preflight and short live checks pass:

```bash
bash /opt/pai/pai-workloads/deploy/run-gamma2-research-service.sh
sudo journalctl -fu pai-gamma2-research
```

The service survives logout, runs the schedule once and stops on the first failure. Rerun the same launcher to resume completed definitions.

Runs logged before the fingerprint was narrowed (December 2026) carry the old fingerprint, which hashed every Python file, so after upgrading they no longer match. If only non-measurement code changed since, resume once with `--trust-previous` (the launcher passes its arguments to `pai-campaign run`); otherwise the runner would redo them. Stop it with:

```bash
sudo systemctl stop pai-gamma2-research
```

The runner can reclaim Windows chunk files only after the worker and exporter have stopped, the Linux inventory still matches its checksums, and Globus has reported a verified archive task. It preserves local metadata, the complete Linux copy, and all failed or interrupted runs. Pending archives retain their spool. If retained data leaves too little space for the next run, the VM's space check stops the campaign; it does not discard unverified data to make room. A failed or timed-out cleanup is reported as a warning and retried before the next run; it does not stop the campaign (on 26 October it did, after a 12-second VM timeout).

The two Azure busy windows were held out of this schedule: on one GPU they never drain. They are collected across all four GPUs by `campaigns/gamma2-azure4.yaml` ([docs/azure4.md](azure4.md)).

## Sources

- [SQuAD 1.1](https://huggingface.co/datasets/rajpurkar/squad): retain CC BY-SA attribution and source IDs.
- [BillSum](https://huggingface.co/datasets/FiscalNote/billsum): legislative summaries, CC0.
- [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp): Python tasks and reference tests, CC BY 4.0.
- [E5-small-v2](https://huggingface.co/intfloat/e5-small-v2): query/passage prefixes and normalized embeddings.
- [torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html): ImageNet initialization; the CIFAR classifier is fitted during preparation.
- [UCI electricity demand](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014): 370 clients, CC BY 4.0. Values are quarter-hour kW observations, averaged to hourly kW. Keep the provider's Portuguese clock labels, including its DST conventions and zero-coded pre-activation periods. Do not present these labels as measured UTC time.
