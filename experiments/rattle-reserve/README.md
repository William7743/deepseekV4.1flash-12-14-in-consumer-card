# A request-local cache for routed expert projections

[Results](../../docs/rattle.md) · [Measurements](../../measurements/rattle-reserve/README.md) · [Independent accounting](../../analysis/rattle_reserve.py)

The [first experiment](../rattle-policy/README.md) used up to 1,536 host buffers for direct reads of cold expert weights. Its matched Go calibration still recorded 859 repeat reads. Can a larger pool keep one copy of every projection that actually misses during a coding turn? Can Linux populate some of those pages before they enter the read path?

The experiment changes **host memory for immutable weight projections**. It leaves GPU expert slots, the KV representation, draft weights and target math unchanged. The same Rattle fifth-position gate is active on both sides of the cache comparison. Each run starts with an independent process. No coding prompt, result, model routing sequence or expert data is carried into another process by the experiment. The operating system retains its page cache.

## Allocation and I/O

- One buffer covers up to 946 pages of 4,096 bytes, including the original alignment allowance. The existing direct-I/O ring maps an anonymous arena. We increase its virtual ceiling to 6,144 buffers, about 22.17 GiB. This is a capacity limit. Actual physical allocation is demand dependent.
- The extra space is available only after long traffic, in the short-request path. The initial size uses the lower of cgroup v2 `memory.high` and `memory.max`, minus `memory.current` and a 12 GiB margin. Missing or restrictive limits leave the ordinary capacity. This one-time estimate does not reserve RAM against later use. A shared host needs monitoring.
- A cursor allocates untouched entries under the same lock. At capacity the original replacement logic still excludes in-flight slots. Owner publication, file offsets, mapped-weight fallback and asynchronous completion checks are unchanged.
- The `warm` arm uses one thread to call [MADV_POPULATE_WRITE](https://man7.org/linux/man-pages/man2/madvise.2.html) on the **anonymous** area from buffer 1,536 through 4,095, or the actual end if smaller. This can prepare 2,560 buffers, about 9.24 GiB. Each call covers at most two projection buffers. It does not fetch any expert weights, select experts or mark a slot ready. This optional interface requires Linux 5.14 or newer. An unsupported call records an error and stops page preparation. Memory pressure can still cause allocation failures.
- At reset the graph owner stops and joins the worker, discards the active arena using `MADV_DONTNEED` and restores the original capacity. The instrumented release time covers the system call, excluding the preceding join. A successful syscall is the release check. It does not establish the change in card memory or peak physical usage.

## Reproduce

Use a private Linux build of the [Rattle controller](../rattle-policy/README.md#integrate-and-check), with the pinned [compute overlay](../compute/README.md#build) in place. Apply this installer to the CPU sources before recompiling. It checks the digests of both patched headers.

```bash
python3 experiments/rattle-reserve/install75.py "$SRC/ggml/src/ggml-cpu"
gcc -std=c11 -pedantic -Wall -Wextra -Werror -O2 -pthread \
  experiments/rattle-reserve/check75.c -o "$LAB/check75"
"$LAB/check75"
cmake --build "$BUILD_DIR" --target llama-server -j 4
PORT=18082 RESERVE_PROFILE=warm bash experiments/rattle-reserve/serve.sh
```

| RESERVE_PROFILE | Host path |
|---|---|
| old | Original upper limit of 1,536 frames |
| large | Up to 6,144 frames and a cursor for free slots |
| warm | Same capacity and cursor plus page preparation |

For the three calibration processes set `S75_AUDIT=1`. This asks the existing I/O checker to read back and compare the first 24 successful asynchronous loads in each process. The count is cumulative across both prompts in that process. Leave this flag unset for held-out measurements. Follow the [measurement order](../../measurements/rattle-reserve/frozen75.json) and [client recipe](../../measurements/rattle-policy/README.md#client-procedure) with `y01`, `y02`, and `y03`. Use the installed four-position build separately for the `base` reference. Stop each disposable server before starting the next.
