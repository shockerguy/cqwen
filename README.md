# Local Qwen3.6-35B-A3B on g6e.xlarge

Local inference for [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)
served by vLLM, with a terminal client.

## Hardware

| | |
|---|---|
| Instance | `g6e.xlarge` (us-east-1) |
| GPU | 1x NVIDIA L40S, 44.39 GiB usable, compute capability 8.9 |
| CPU / RAM | 4 vCPU AMD EPYC 7R13, 30 GB |
| Python env | `/opt/pytorch` -- Python 3.13, torch 2.11+cu130, vLLM 0.25.1 |

The BF16 release is 71.9 GB and does not fit, so the server always runs
quantized weights. FP8 is native on this GPU; NVFP4 is not (it needs compute
capability 10.0), which rules out every `*-NVFP4` repo.

## Quick start

```bash
sudo systemctl start qwen-vllm     # first boot takes several minutes
qwen                               # interactive REPL
qwen "explain io_uring"            # one-shot
cat server.py | qwen "review this" # stdin as context
qwen -i screenshot.png "what broke?"
```

`qwen` lives at `bin/qwen`; add `/home/ec2-user/cqwen/bin` to `PATH`.

## Layout

```
config.env                 active profile, host/port, API key
scripts/serve.sh           launcher; reads config.env + a profile
scripts/profiles/fp8.env   FP8 weights, MTP speculative decoding
scripts/profiles/awq.env   AWQ INT4 weights
scripts/switch.sh          swap profile, restart service, wait for ready
scripts/download.sh        pulls both weight sets into the HF cache
cli/qwen.py                terminal client
bin/qwen                   wrapper that uses /opt/pytorch's Python
bench/bench.py             prefill / decode / concurrency benchmark
systemd/qwen-vllm.service  unit file
logs/                      server and download logs
```

## Switching quantization

```bash
scripts/switch.sh awq     # or fp8
```

That rewrites `QWEN_PROFILE` in `config.env`, restarts the service, and blocks
until the endpoint actually answers -- weight loading and CUDA graph capture
take a few minutes, so "restarted" is well before "ready". Equivalent by hand:

```bash
QWEN_PROFILE=awq      # edit config.env
sudo systemctl restart qwen-vllm
```

Both weight sets stay in `~/.cache/huggingface/hub`, so switching costs only
the model load time. The CLI talks HTTP and needs no change.

| profile | repo | weights | KV dtype | speculative decoding |
|---|---|---|---|---|
| `fp8` | `Qwen/Qwen3.6-35B-A3B-FP8` | 34.9 GiB | fp8 | MTP, 1 draft token |
| `awq` | `cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit` | 23.3 GiB | bf16 | none (no MTP head in repo) |

Quality note: FP8 is the official quantization and is effectively lossless.
AWQ INT4 is riskier here than the usual dense-model case because
`moe_intermediate_size` is only 512, so a 4-bit group spans a large fraction
of each expert row; this repo uses `group_size 32` to compensate. Long
reasoning chains compound small per-token errors, so prefer `fp8` for
math and agentic work.

## Why these flags

The model is a hybrid: 30 Gated-DeltaNet (linear attention) layers and 10 full
attention layers, plus a 256-expert MoE with 8 routed + 1 shared expert active.

- **`--max-num-seqs` is small (16 / 32).** Each concurrent sequence pins about
  60 MiB of DeltaNet recurrent state (30 layers x 32 v-heads x 128 x 128, fp32).
  vLLM's default of 1024 would demand roughly 60 GiB of state cache alone.
- **`--kv-cache-dtype fp8` on the FP8 profile.** Only 10 of 40 layers keep a KV
  cache, at 2 KV heads and head_dim 256, so 262144 tokens costs ~5 GiB in bf16
  and ~2.5 GiB in fp8. The FP8 profile needs that 2.5 GiB back.
- **`--speculative-config qwen3_5_mtp`.** The official repo ships
  `mtp.safetensors`, a 1-layer multi-token-prediction head. This is the single
  largest decode speedup available here.
- **`--async-scheduling`.** Only 4 vCPU, so host-side scheduling gaps are a
  real bottleneck at high token rates.
- **`--reasoning-parser qwen3`** splits thinking traces into
  `reasoning_content`; **`--tool-call-parser qwen3_coder`** enables tool calls.
- **`--enable-prefix-caching`** makes multi-turn REPL sessions re-use the
  prefix instead of re-prefilling history each turn.

Selected kernels on this GPU: FlashInfer attention, Triton/FLA GDN prefill,
Triton blockwise FP8 GEMM, Triton FP8 MoE. Setting
`VLLM_TEST_FORCE_FP8_MARLIN=1` switches the MoE to Marlin, which can win at
batch 1 on Ada -- see the benchmark section.

## CLI

```
qwen                          REPL
qwen "prompt"                 one-shot
cat f | qwen "prompt"         stdin appended as context
qwen -i a.png -i b.png "..."  images (also .mp4 etc via the same flag)
qwen -s notes "..."           named session, persisted across runs
qwen --no-think "..."         disable reasoning mode
qwen --json "..."             machine-readable output
qwen --stats "..."            print ttft and tok/s
```

Sampling defaults follow the model card: `--preset thinking` (temp 1.0,
top_p 0.95, top_k 20, presence 1.5), `--preset coding` (temp 0.6, presence 0),
`--preset instruct` (temp 0.7, top_p 0.80, presence 1.5).

REPL commands: `/think`, `/nothink`, `/thinking`, `/preset`, `/temp`,
`/system`, `/image`, `/clear`, `/retry`, `/save`, `/load`, `/sessions`,
`/stats`, `/help`, `/exit`.

Images are downscaled to a 1536 px long edge before upload (`--max-image-side`)
because the vision tower bills roughly one token per 28x28 patch.

## Tool calling

The model is natively trained for tool use and the server runs
`--enable-auto-tool-choice --tool-call-parser qwen3_coder`, so emissions come
back as OpenAI-shaped `tool_calls`. The CLI registers tools, executes them
locally, feeds results back, and loops until the model stops asking.

```bash
qwen --tools cli/tools.example.json                        # REPL with tools
qwen --tools cli/tools.example.json --auto-approve "how much GPU memory is used?"
qwen --list-tools --tools cli/tools.example.json           # what is registered
```

A tool entry is an ordinary OpenAI function schema plus an `exec` block saying
how to run it. The `exec` key is stripped before the schema is sent upstream.

```json
{
  "type": "function",
  "function": {
    "name": "list_directory",
    "description": "List the contents of a directory on this machine.",
    "parameters": {
      "type": "object",
      "properties": { "path": { "type": "string" } },
      "required": ["path"]
    }
  },
  "exec": { "argv": ["ls", "-la", "--", "{path}"], "confirm": false }
}
```

`exec` fields:

| field | meaning |
|---|---|
| `argv` | command as a list; `{name}` placeholders are filled from the model's arguments |
| `confirm` | ask before running (default `true`) |
| `stdin_json` | also pass the whole arguments object as JSON on stdin (default `false`) |
| `timeout` | seconds before the call is killed (default 60) |

**Safety.** `argv` is executed directly, never through a shell, so an argument
value cannot inject a second command -- the worst a hostile value does is
become a strange argument to the program you named. Beyond that:

- Tools default to `confirm: true`, prompting before each run.
- With no terminal attached (piped or scripted), a confirm-gated tool refuses
  rather than silently running; `--auto-approve` is required to proceed.
- `--max-tool-rounds` (default 8) bounds a model that keeps calling tools.
- Tool output is truncated to 8000 characters before going back into context.

Still: a tool is a program the model chooses to run with arguments it chooses.
Only register commands you would be comfortable having invoked with
adversarial arguments, and keep `confirm: true` for anything that writes,
deletes, or talks to the network.

REPL: `/tools` lists them, `/tools PATH` loads more, `/approve` toggles
auto-approval.

## Measured results

Both profiles, same benchmark, L40S, 2026-07-25. `decode/s` is a single
stream's rate excluding prefill; `total/s` is aggregate across all concurrent
streams.

| scenario | conc | FP8 ttft | FP8 decode/s | FP8 total/s | AWQ ttft | AWQ decode/s | AWQ total/s |
|---|---|---|---|---|---|---|---|
| short prompt | 1 | 0.047s | **131.3** | 128.2 | 0.046s | 115.4 | 113.0 |
| short prompt | 4 | 2.876s | **107.1** | 194.4 | 0.638s | 89.0 | 291.2 |
| short prompt | 16 | 0.401s | **91.6** | **1165.3** | 0.676s | 66.8 | 908.4 |
| 8k prefill | 1 | 0.525s | 111.7 | 90.9 | **0.367s** | 112.0 | 96.5 |
| 8k prefill | 4 | 0.763s | **89.1** | 276.8 | **0.162s** | 88.1 | 333.6 |
| 8k prefill | 16 | 1.125s | **69.1** | 839.2 | **0.419s** | 61.5 | 892.0 |

FP8 draft acceptance: **82.7%** of 5982 draft tokens; mean acceptance length
1.96 out of a possible 2.0 on reasoning traces.

**FP8 wins decode despite reading twice the weight bytes per token**, because
the MTP draft head nearly doubles tokens per forward pass and AWQ has no draft
head to use. AWQ wins prefill TTFT (Marlin WNA16 kernels) and carries 796,712
KV tokens against FP8's 428,429.

Quality probes: FP8 7/8, AWQ 7/8 — same probe failed on both, in the same way
(the model burned its whole 4096-token thinking budget on a "reply in exactly
three words" constraint and returned empty content). The suite is too small to
separate these two quantizations; treat it as a smoke test, not evidence they
are equivalent. The theoretical concern about INT4 on 512-wide experts stands
unmeasured.

`config.env` therefore ships `QWEN_PROFILE=fp8`: faster decode, official
weights, and no measured quality downside.

```bash
source /opt/pytorch/bin/activate
python bench/bench.py  --tag fp8 --json logs/bench-fp8-spec1.json
python bench/quality.py --tag fp8 --json logs/quality-fp8.json
```

To isolate the MTP contribution, restart with `QWEN_NO_SPEC=1 scripts/serve.sh
fp8` and re-run. That measurement has not been taken yet.

When switching profiles by hand, wait for the GPU to actually release memory
before starting the next server -- `nvidia-smi --query-compute-apps=pid,used_memory
--format=csv` should be empty. A killed vLLM leaves its EngineCore child
holding VRAM for a while, and the next start fails with "Free memory on device
cuda:0 ... is less than desired GPU memory utilization". `systemctl restart`
handles this correctly.

## Known environment quirk

`/opt/pytorch` ships nvcc 13.2 against CUDA 13.0 headers. Anything FlashInfer
JIT-compiles therefore dies with:

```
cuda_toolkit.h:41:8: error: "CUDA compiler and CUDA toolkit headers are incompatible"
```

The mismatch is genuine, not an over-strict guard: `/opt/pytorch/cuda` (a
symlink to the `nvidia/cu13` wheel) carries `CUDART_VERSION 13000` headers next
to an nvcc 13.2 binary. Defining `CCCL_DISABLE_CTK_COMPATIBILITY_CHECK` gets
past the `#error` and then fails deeper with `macro "__cudaLaunch" requires 2
arguments`, so there is no safe way to JIT through FlashInfer here.

`serve.sh` therefore avoids every FlashInfer JIT path:

- `VLLM_USE_FLASHINFER_SAMPLER=0` -- sampling uses vLLM's native PyTorch path.
- `--attention-backend TRITON_ATTN` -- FlashInfer's precompiled cubins do not
  cover this model's head_dim 256 combined with an fp8 KV cache, so attention
  would otherwise JIT and crash on the first request.

Only 10 of 40 layers use full attention at all, so the cost of Triton over
FlashInfer is small here. Fixing this properly means installing a toolkit whose
nvcc and headers agree.

## Operations

```bash
sudo systemctl {start,stop,restart,status} qwen-vllm
journalctl -u qwen-vllm -f
scripts/serve.sh fp8            # foreground, for debugging
curl localhost:8000/v1/models
```

The unit starts on boot and restarts on failure, but gives up after 3 failures
in 10 minutes so a bad config cannot thrash. After fixing one, clear the
counter with `sudo systemctl reset-failed qwen-vllm`.

Sessions and input history live under
`~/.local/share/cqwen/{sessions,history}`.

Note that `serve.sh` disables `set -u` around the venv activation: that script
reads `$LD_LIBRARY_PATH` without a default, which is set in an interactive
shell but not in systemd's environment. Removing that guard breaks the service
while leaving manual runs working.

The server binds `127.0.0.1` and vLLM ships **no authentication**. Before
changing `QWEN_HOST` to `0.0.0.0`, set `QWEN_API_KEY` in `config.env` and
restrict the instance security group -- an open endpoint is an open shell
onto your GPU budget.
