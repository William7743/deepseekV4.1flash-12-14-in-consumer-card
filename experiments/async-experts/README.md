# Local read scheduling for one S4000

[Measurements and decision](../../docs/async-experts.md) · [Run receipts](../../measurements/async-experts/README.md) · [Audit](../../analysis/async_experts.py)

This is a Linux file-backed adaptation of a scheduling idea in [MiniMax's MFlashKV](https://github.com/MiniMax-AI/MFlashKV). It reads **expert weights** selected by DeepSeek V4.1 Flash 1214. Attention, router scores, KV locations and the six original model files stay unchanged. The MUSA release of MFlashKV uses mp_31 doorbells, a registered mlx5 path and a storage target. The measured host was an mp_22 S4000 container with an XFS mount. It had no RDMA device files or dedicated NVMe target. The local experiment requires none of those services.

## Two-stage operation

1. The existing graph resolves one group per active CPU expert. The admission policy uses only the current prompt's observed tail and the current request's earlier hits and reads. It does not forecast the next token or access a future route.
2. The [ring](host.patch) claims a frame protected by its layer epoch. The [native issuer](s52-native.h) submits one aligned O_DIRECT read for one missing projection. A refused submission falls through to the original synchronous read. An accepted operation returns control to the worker. It can execute available tiles or prepare the other path.
3. When a worker reaches unavailable work, one collector can request up to 32 completions at once. It [checks the completion](s52-finish.h), stores a successful entry, then releases the dependent computation. On a short or failed completion it invalidates that entry and uses the original mapped matrix. A bounded kernel wait by the collector can still incur latency. This implementation retains CPU coordination.
4. The [retention code](s51-tail.h) gives a bounded eviction delay for a hit in the last 16 prefill positions, a second bonus inside four positions, and separate bonuses for multiple prefill uses, subsequent hits and rereads. All layers share the existing request-local ring. Slots in use in the current epoch remain excluded from eviction. The code resets the request metadata and discards the temporary pages at the long-session boundary.

With 4 KiB pages, a 3,870,720-byte projection may need 946 pages of I/O including alignment. The previous floor is 1,104 frames. The cap is 1,536, an increase of at most 1.56 GiB of host memory. At the beginning of a short request the policy uses the smaller of cgroup v2 memory.high and memory.max, subtracts memory.current and a 1 GiB margin, then bounds the resulting number of frames between floor and cap. Unavailable limits keep the previous floor. The margin controls expansion only. It does not guarantee free memory under competing activity.

## Build on the same platform

Use the [routed-flow build guide](../routed-flow/README.md#build) with a fresh checkout. Apply the original host stack through `experiments/routed-flow/apply.sh`. **Skip** the separate five-position patch in that guide. Apply these patches before compiling the host. Use the existing routed-flow device build without changing any GPU kernels.

```bash
bash experiments/async-experts/apply.sh "$SRC"
# Only for a separate build that will use the confidence policy
bash experiments/async-experts/apply.sh "$SRC" confidence
cmake --build "$BUILD_DIR" --target llama-server -j 4
```

The first command checks the host input and output [digests](host.txt). The second checks the optional [confidence build](confidence.txt). This code is limited to the tested Linux x86-64, AVX-512/VNNI and single-slot profile. It uses the Linux native AIO ABI. Failure to create a queue retains synchronous I/O. Confirm actual `S52` submission counts before calling a test asynchronous.

| Configuration | Launch command after setting the variables in the build guide |
|---|---|
| Installed control | Original switch-intervals checkout and `bash experiments/switch-intervals/serve.sh` |
| Development control | Routed-flow checkout and `bash experiments/routed-flow/serve.sh` |
| New file path and original four proposals | `ROUTED_FLOW_MODE=async bash experiments/routed-flow/serve.sh` |
| Verify the exact computations and sample aligned reads | `ROUTED_FLOW_MODE=async-check bash experiments/routed-flow/serve.sh` |
| Combined candidate | `ROUTED_FLOW_MODE=confidence bash experiments/routed-flow/serve.sh` |

The confidence arm uses the [separate proposal patch](confidence.patch). With greedy generation, it considers the wider block for the first three passes or when at least 78% of previously proposed positions survived and half the passes were completely accepted. It submits the fifth candidate to the target only when the product of five finite confidence-head estimates is at least 0.78. This is an experimental decision score. We did not calibrate it as a probability. Missing or invalid scores take the four-proposal path. The target keeps four rollback positions. A longer proposal uses the server's native checkpoint fallback on rejection. The long-session branch continues to request at most two proposals.

## Run the same schedule

Prepare the [long fixture](../lookahead/README.md#make-the-inputs) and the [same local variables](../routed-flow/README.md#client-periods) used by the earlier experiment. Only one server should run at a time. Use each label in a new disposable process in this order, stopping between labels.

```text
i1xbase  i1xnew  i2xnew  i2xbase  i3xnew  i3xbase  i4xbase  i4xnew
```

```bash
set -euo pipefail
umask 077
[[ "$PERIOD" =~ ^i([1-4])x(base|new)$ ]] || exit 2
question=i0${BASH_REMATCH[1]}
dest="$LAB/$PERIOD"
mkdir "$dest"
record_phase() {
  python3 scripts/first_trials.py --pid "$PID" --port 18082 --allow-ram-cache \
    --slot "$SNAP" --cases "$CASE" --mode "$PERIOD" --timeout 450 \
    --epoch "$1" --schedule "$2" --out "$dest/$3.jsonl" \
    --quota "$dest/$3.quota.csv" --faults "$dest/$3.faults.csv"
}
record_phase 1 L,L learn
record_phase 10 "$question,L" exposure
```

The public workload is no longer unseen. Use independent questions and lock a new order and build manifest before a new evaluation. The archived result is reproducible from the included receipts with `python3 analysis/async_experts.py`.

## Read-only Linux check

Use a quiet host and a regular local file of at least 32 GiB supporting direct reads. The test only reads the file. All scratch and result buffers are process-owned. It exercises 156 read attempts, including one deliberately invalid descriptor and one offset beyond end of file.

```bash
gcc -O3 -fopenmp -std=c11 -Iexperiments/async-experts \
  experiments/async-experts/check52.c -o "$LAB/check52"
"$LAB/check52" "$READ_ONLY_FILE"
```
