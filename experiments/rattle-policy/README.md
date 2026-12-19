# A Rattle-generated rule for DSpark

[Measurements](../../measurements/rattle-policy/README.md) · [Results](../../docs/rattle.md) · [Audit](../../analysis/rattle_policy.py) · [Second trial](../rattle-reserve/README.md)

This experiment targets one greedy client on the [S4000 DSpark stack](../spec-policy/README.md). The [Rattle program](policy/src/main.rt) runs **at build time**. Its output is compiled into the server. At inference time the host makes an integer comparison before asking the target to verify the proposed tokens. Neither the Rattle executable nor AnTT runs in the token loop.

## What the gate costs and saves

The existing policy estimates tokens delivered per unit time using current confidence, recent acceptances and per-request measurements. A strong recent history can still carry a weak fifth draft into verification. The gate can cut that prefix by one. The calibration-only two-position variant can also remove a weak fourth. Neither can lengthen the draft or grant acceptance.

Let `q` be the rounded probability of reaching position `k`, `r` the rounded probability of reaching its predecessor, and `p` the estimated incremental cost relative to the shorter block. All three use per mille. The base step provides one token. Assuming every earlier position before the predecessor succeeds gives an upper estimate of `(k - 1) + r / 1000` tokens at the shorter width. To pay for the extra cost at that estimate, require

```text
1000 × q ≥ p × (1000 × (k − 1) + r)
q ≥ (k − 1) × p + ceil(p × r / 1000)
```

With a 10% premium and 90% probability of reaching four, a fifth needs at least 49% joint confidence. The comparison is conservative and retains a tie. It uses uncalibrated scores. A shortened block can lose a good proposal, move the next starting position and change subsequent prices. Saving verification work does not refund the cost of generating the draft.

## Build the table

Use a private Linux x86-64 workspace with GNU utilities and a Rust installation matching the pinned [AnTT tree](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56/antt). The measured build used Rust nightly 2026-08-15. Run the following from this repository root. Set `LAB` to an existing private directory without whitespace. The table build requires no model or GPU.

```bash
export CODE="$LAB/rattle-src"
git clone https://github.com/anthropics/rattle.git "$CODE"
git -C "$CODE" checkout --detach 3237c1496bb7566637d2bacf51c67d8c984d4e56
(cd "$CODE/antt" && cargo build --locked --release -p antt -j 10)
bash experiments/rattle-policy/build.sh "$LAB/generated"
cmp "$LAB/generated/threshold.bin" measurements/rattle-policy/compiler/threshold.bin
```

The [Stage 0 driver](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/reference/stage0/README.md) requires `--unproved`. It checks a backend theorem and has explicit limitations for application contracts and borrowing. The small [OS library](os/src/lib.rt) declares a Linux write syscall. The measured build reused outputs of the unchanged core library's name resolution after moving the syscall into the OS library. The reproduction script starts clean. The driver reported 101 skipped core items, no skipped policy or OS items, and no uncompiled functions in the emitted program.

**Verification boundary.** [AnTT](guard/src/Lib.antt) separately checked six statements with its cache off. They establish the keep and skip inequalities for both widths, the byte bound and the table index bound on natural numbers. The proof uses the product as a parameter. It does not prove the Rattle program, pointer handling, C++ integration, confidence calibration or speed. A separate mutation changing 999 to 998 failed. [The installer](install74.py) checks the unique ceiling inequality for every one of the 121,121 bytes before embedding it. The CPU tests verify the final dispatch near its boundaries.

## Integrate and check

Prepare a private copy through the [spec-policy installation](../spec-policy/README.md#build) step, before compiling. The exact input source is checked. To reproduce the experiment without rebuilding Rattle, use the checked-in binary table below.

```bash
python3 experiments/rattle-policy/install74.py measurements/rattle-policy/compiler/threshold.bin --common "$SRC/common"
g++ -std=c++17 -O3 -mavx2 -Wall -Wextra -Werror -I"$SRC/common" \
  experiments/rattle-policy/check74.cpp -o "$LAB/check74"
"$LAB/check74"
cmake --build "$BUILD_DIR" --target llama-server -j 4
PORT=18082 RATTLE_PROFILE=gate bash experiments/rattle-policy/serve.sh
```

| RATTLE_PROFILE | Decision |
|---|---|
| old | Cost-based DSpark with the additional gate off |
| gate | Apply the fifth-position hurdle |
| two | Apply the fifth hurdle, then the fourth if four remain |
| verify | Same as two with a second sampler check, excluded from speed comparisons |

Keep the other launch variables from the [compute recipe](../compute/README.md#run-the-comparison). Each server is disposable. The installed reference has its own build and a four-token cap. Never use this single-slot experimental controller as a shared server.

For Windows synthetic checks use the [separate CPU fixture](../spec-policy/README.md#standalone-checks) and add `--fixture` to the installer. The fixture uses a local dispatch callback. The replacement Windows speculative translation unit was compiled at `-O0` without an explicit AVX2 flag after two AVX2 builds crashed at draft initialization. The S4000 Linux build retained its existing compiler flags with AVX2 enabled. Run the following against the CPU executable.

```bash
python experiments/rattle-policy/check_streams74.py "$BUILD_DIR/bin/llama-server.exe" "$SRC" "$LAB/fixtures.csv"
```

The 120 synthetic streams checked token IDs and output text. They exercised the lookup but never clipped a prefix. The S4000 records provide the evidence of actual clipping.
