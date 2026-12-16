# One-slot GPU KV experiment

[Result and decision](../../docs/kv-placement.md) · [Measured records](../../measurements/kv/) · [Offline audit](../../analysis/kv_experiment.py)

The experimental library shares one mutable cache and one score buffer with a single target graph. Run one execution slot and one benchmark client. Concurrent graph evaluation, multi-user traffic, very long generations and multiple devices are untested. The normal server launcher stays separate. The experiment never edits an existing choice of model or server.

## Architecture

- The GGML host cache is authoritative. On eligible three-position target passes, copy the selected F16 KV rows into a GPU mirror. Compute query–key scores with full F32 queries. Keep normalization, the value update and unsupported shapes on the CPU.
- The first version maps cache rows by tensor index and computes all 64 heads' scores before continuing. The second version retains rows by their exact contents. It allows a partial head split, using the other CPU workers on the remaining heads while the GPU is busy.
- GPU weights grow from the low end of a reserved region. KV pages consume the high end. The allocator checks each new page request before use, clears retired slot records, and updates the admission ceiling. The same device stream orders KV updates and expert weight transfers. A mode switch resets the GPU mirror and returns expert capacity.
- The 32 extra triplet equivalents in the launcher are used only for the spare control. The shared mode must take KV space from the 3,450-slot expert budget. The lab keeps the reserve and scratch allocation available across modes for comparable conditions.
- The isolated test has 8,704 physical key columns per view as its dispatch guard, at most three positions and 64 heads with a 512-value dimension. Other shapes stay on the CPU. The limit concerns this operator, not the server context configuration. The experimental code is specialized for the pinned model and one graph at a time.

## Build on Linux

Use the [S4000 prerequisites](../../tensor/README.md) and the same verified Q2_K_S and DSpark 1214 GGUF files. The client needs Python 3 and requests. A local checkout of llama.cpp must contain commit `1f073164f92910765f9d4bbb1813af7b911f0d12`. Run from the lab repository root. The builder copies the baseline files from the [37-file release manifest](../../measurements/tensor/engram-manifest.json), clones the local upstream checkout into a new directory and applies the experimental patches there. The original checkout is unchanged. Use `--prepare-only` to check source preparation without building.

```bash
E=experiments/kv
export MODEL="/path/to/DeepSeek-V4.1-Flash-1214-Q2_K_S-00001-of-00006.gguf"
export DRAFT="/path/to/dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf"
export CPU_LIST=32-63 THREADS=14 PORT=18082
python3 "$E/prepare.py" --upstream /path/to/llama.cpp --variant overlap --work results/kv-overlap
```

Use an otherwise idle card with sufficient free memory. The tests also retained a small fallback server, which was idle. Keep MODEL and DRAFT as absolute paths. Use a suitable CPU mask for your machine. Run only one full-size profile at a time.

## Single-build replay

```bash
E=experiments/kv
W=results/kv-overlap
R=results/kv-session
bash "$E/serve.sh" "$W" "$R"
```

In a second terminal at the repository root, wait for the health check to return ok and run the client.

```bash
E=experiments/kv
R=results/kv-session
curl -fsS http://127.0.0.1:18082/health
python3 "$E/session.py" --run "$R" --label confirm --source-dir scripts \
    --levels 128,512,2048,4096,8192 --heads 48 --check-heads 48 \
    --pairs 4 --order 012,210,201,102
```

After the run, stop this foreground test server with Ctrl+C and wait for shutdown. Then collect the completed epochs.

```bash
python3 "$E/collect.py" "$R" confirm results/confirmation.jsonl
```

The health check must report ok. Do not reuse a run directory with a running process. The client uses the local server PID for process counters. The output directory must be private. It stores prompt state, model KV snapshots and server logs. Keep these files local. Collect only after the last epoch has ended.

### Replaying the archived sequence

The single-build command above creates a new conversation. In the recorded study the final confirmation used the exact same prefixes as two earlier trials. To reproduce that order, use new directories, a common filesystem for the snapshots and the following procedure.

1. Build the `index` variant in a second working directory. Start its isolated server in a fresh directory `R1`. Run the short X and Y calibration using `python3 scripts/bench.py --port 18082 --rounds 1 --out "$R1/start.jsonl"`. Run the first series with `--run "$R1" --label first --source-dir scripts --levels 128,512,2048,4096 --heads 64 --pairs 2 --base-epoch 100000`. Shut down that test process. Pass `--index` to the collector.
2. Start the `overlap` server in a new directory `R2`. Warm it with X and Y once. Replay the saved prefixes in that same process using the commands below. Each numeric order specifies CPU (0), expert-backed KV (1) or spare-backed KV (2). Mode 3 is the untimed CPU shadow comparison. Controls are written at request boundaries.
3. Stop the overlap process before launching an unmodified `tensor-engram` server for the final `--plain` check. Set SLOT_DIR to the absolute path of a new private plain run directory. Write that server's PID to `$SLOT_DIR/pid` and redirect its log to `$SLOT_DIR/srv.log`. Use the same 18082 port. After X/Y warm-up, run the final command below. The control file in that directory has no effect on the unmodified server.

```bash
# R1 and R2 are the private run directories, not the build trees.
E=experiments/kv
F=results/kv-cases
python3 "$E/session.py" --run "$R2" --source-dir scripts --label interleaved \
    --levels 128,512,2048,4096 --reuse "$R1" --restore-only --heads 32
python3 "$E/session.py" --run "$R2" --source-dir scripts --label headgrid \
    --levels 512,2048,4096 --reuse "$R1" --restore-only --base-epoch 4000000 \
    --modes 0/32,1/16,1/32,1/48,1/64
python3 "$E/session.py" --run "$R2" --source-dir scripts --label long8 \
    --levels 128,512,2048,4096,8192 --reuse "$R1" --begin 4096 --base-epoch 5000000
python3 "$E/fixtures.py" "$R1" "$R2" "$F"
python3 "$E/session.py" --run "$R2" --source-dir scripts --label growth \
    --levels 128,512,2048,4096,8192 --reuse "$F" --experiment cases --restore-only \
    --heads 48 --sequence --pairs 1 --base-epoch 7000000
python3 "$E/session.py" --run "$R2" --source-dir scripts --label confirm \
    --levels 128,512,2048,4096,8192 --reuse "$F" --experiment cases --restore-only \
    --heads 48 --check-heads 48 --pairs 4 --order 012,210,201,102 --base-epoch 8500000
# In the separate unmodified-server session described in step 3
python3 "$E/session.py" --run "$SLOT_DIR" --source-dir scripts --label original \
    --levels 128,512,2048,4096,8192 --reuse "$F" --experiment cases --restore-only \
    --plain --pairs 3 --base-epoch 10200000
```

The first call for a new level freezes a prefix eight tokens before the end of the question. Every replay restores it, preserving the conversation and workload. Disk reads during decode exclude the preceding restore. The source inputs come from public scripts in the tested revision. If these scripts change, prompt hashes will also change. Use the archived output hashes only when the corresponding input and settings match.
