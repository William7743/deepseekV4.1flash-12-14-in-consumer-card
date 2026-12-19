#!/usr/bin/env bash
# Rebuild the device library from the unmodified tensor sources.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
out="${1:?Select a new absolute path for libs4residency.so}"
if [[ "$out" != /* || -e "$out" || ! -d "$(dirname "$out")" ]]; then
    echo "Use a new absolute output path with an existing parent." >&2
    exit 2
fi
export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
export PATH="$MUSA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}"
extra_changes=()
case "${RESIDENCY_BUILD:-lab}" in
    lab) changes=lab-device.patch; symbols=(s4_cont_prime s4_cont_repair s4_progress_config);;
    coding) changes=coding-device.patch; symbols=();;
    adaptive|first-use)
        changes=lab-device.patch
        extra_changes=("$here/../adaptive/device.patch")
        symbols=(s4_cont_prime s4_cont_repair s4_progress_config s4_set_workload s4_end_workload)
        if [[ "$RESIDENCY_BUILD" == first-use ]]; then
            extra_changes+=("$here/../first-use/device.patch")
            symbols+=(s4_stage_prior20)
        fi;;
    *) echo "Use lab, coding, adaptive or first-use" >&2; exit 2;;
esac
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$work"/{tensor,bridge,hybrid}
cp "$root"/tensor/{experts.mu,rows.mu,q8.mu,tensor-q2.cuh,s4-hybrid.h} "$work/tensor/"
cp "$root/bridge/s4-bridge.h" "$work/bridge/"
cp "$root/hybrid/q2.cuh" "$work/hybrid/"
cp "$here/../continuation/s4-cont-memory.cuh" "$here/overlap.cuh" "$work/tensor/"
if [[ "${RESIDENCY_BUILD:-lab}" == adaptive || "${RESIDENCY_BUILD:-lab}" == first-use ]]; then
    cp "$here/../adaptive/"{adaptive,balance}.cuh "$work/tensor/"
fi
(
    cd "$work"
    for p in "$here/../decode/graphs.patch" "$here/../agent/index.patch" \
        "$here/../continuation/device.patch" "$here/$changes" "${extra_changes[@]}"; do
        git apply --no-index --check "$p"
        git apply --no-index "$p"
    done
    if [[ "${RESIDENCY_BUILD:-lab}" == first-use ]]; then
        python3 "$here/../first-use/prior.py" "$work/tensor/heat20.cuh"
        while read -r path before after; do
            if [[ "$path" == tensor/* ]]; then
                echo "$after  $path" | sha256sum -c -
            fi
        done <"$here/../first-use/fingerprints.txt"
        # Optional diagnostic builds share the checked sources above.
        d="$here/../first-use/diagnostic"
        patches=()
        case "${FIRST_USE_VARIANT:-balanced}" in
            base) ;;
            tier-gpu|tier-cpu) patches=(audit);;
            balanced|tier-distinct|tier-mix) patches=(audit distinct);;
            tier-early) patches=(audit distinct early);;
            overlap)
                patches=(overlap-device)
                python3 "$here/../first-use/prior.py" "$work/prior-three.cuh" --three
                mv "$work/prior-three.cuh" "$work/tensor/heat20.cuh"
                symbols=(s4_cont_prime s4_cont_repair s4_progress_config s4_set_workload s4_end_workload);;
            cycles) patches=(cycles-device);;
            *) echo "Unknown first-use variant" >&2; exit 2;;
        esac
        for stage in "${patches[@]}"; do
            git apply --no-index --check "$d/$stage.patch"
            git apply --no-index "$d/$stage.patch"
        done
    fi
    if [[ "${S4_BUILD_AGENT_PREFILL:-0}" = 1 ]]; then
        [[ "${RESIDENCY_BUILD:-lab}" = first-use && "${FIRST_USE_VARIANT:-balanced}" = balanced ]] || {
            echo 'The prefill patch requires a balanced first-use build.' >&2
            exit 2
        }
        bash "$here/../agent/prefill/apply.sh" "$work" device
    fi
    if [[ "${S4_BUILD_AGENT_PANELS:-0}" = 1 ]]; then
        [[ "${S4_BUILD_AGENT_PREFILL:-0}" = 1 ]] || {
            echo 'Apply the prefill patch before building the panels.' >&2
            exit 2
        }
        bash "$here/../agent/panels/apply.sh" "$work" device
        symbols+=(s4_wide8)
    fi
    if [[ "${S4_BUILD_LOOKAHEAD:-0}" = 1 ]]; then
        [[ "${S4_BUILD_AGENT_PANELS:-0}" = 1 ]] || {
            echo 'The single-user changes require the checked panel build.' >&2
            exit 2
        }
        bash "$here/../lookahead/apply.sh" "$work" device
    fi
    if [[ "${S4_BUILD_SWITCH:-0}" = 1 ]]; then
        [[ "${S4_BUILD_LOOKAHEAD:-0}" = 1 ]] || {
            echo 'Use the lookahead patch stack before the switch build.' >&2
            exit 2
        }
        bash "$here/../switch-intervals/apply.sh" "$work" device
    fi
    if [[ "${S4_BUILD_ROUTED_FLOW:-0}" = 1 ]]; then
        [[ "${S4_BUILD_SWITCH:-0}" = 1 ]] || {
            echo 'Apply the switch build first.' >&2
            exit 2
        }
        bash "$here/../routed-flow/apply.sh" "$work" device
        symbols+=(s47_ab_begin s47_ab_end)
    fi
    if [[ "${S4_BUILD_EARLY_IO:-0}" = 1 ]]; then
        [[ "${S4_BUILD_ROUTED_FLOW:-0}" = 1 ]] || {
            echo 'Apply the routed-flow device patch first.' >&2
            exit 2
        }
        cp "$here/../early-io/cpu-only68.cuh" tensor/
        printf '#include "cpu-only68.cuh"\n' >> tensor/experts.mu
        symbols+=(s68_cpu_only)
    fi
    if [[ "${S4_BUILD_COMPUTE:-0}" = 1 ]]; then
        [[ "${S4_BUILD_EARLY_IO:-0}" = 1 ]] || {
            echo 'Apply the early-io device patch first.' >&2
            exit 2
        }
        python3 "$here/../compute/install.py" device tensor
        symbols+=(s70_dense_start s70_dense_join s70_finish_route)
    fi
    if [[ "${S4_BUILD_VERIFY76:-0}" = 1 ]]; then
        [[ "${S4_BUILD_COMPUTE:-0}" = 1 ]] || {
            echo 'Verification needs the complete compute patch.' >&2
            exit 2
        }
        python3 "$here/../verification/install76.py" device tensor
        symbols+=(s76_borrow s76_release)
    fi
    if [[ "${S4_BUILD_WAITS77:-0}" = 1 ]]; then
        [[ "${S4_BUILD_VERIFY76:-0}" = 1 ]] || {
            echo 'The transfer changes need the verification build.' >&2
            exit 2
        }
        python3 "$here/../verify-waits/install77.py" device tensor
    fi
    cd tensor
    flags=(-O3 -Od3 -std=c++17 -x musa -mtgpu --cuda-gpu-arch=mp_22 -I"$MUSA_HOME/include" -fPIC)
    for src in experts rows index; do
        mcc "${flags[@]}" -c "$src.mu" -o "$src.o"
    done
    g++ -shared -Wl,-z,defs -o candidate.so experts.o rows.o index.o -L"$MUSA_HOME/lib" -lmusart -pthread
    nm -D candidate.so >symbols.txt
    for fn in s4_get_ops s4_cont_image s4_cont_score s4_cont_finish s4_release_model "${symbols[@]}"; do
        grep -q " T $fn$" symbols.txt
    done
    if [[ "${S4_BUILD_LOOKAHEAD:-0}" = 1 && -n "${S4_CHECK_LOOKAHEAD:-}" ]]; then
        bash "$here/../lookahead/check.sh" "$work/tensor" "$S4_CHECK_LOOKAHEAD"
    fi
    if [[ "${S4_BUILD_SWITCH:-0}" = 1 && -n "${S4_CHECK_PAIRS:-}" ]]; then
        [[ "$S4_CHECK_PAIRS" = /* && ! -e "$S4_CHECK_PAIRS" && ! -L "$S4_CHECK_PAIRS" ]]
        mcc "${flags[@]}" -I"$PWD" "$here/../switch-intervals/check-pairs.mu" \
            -L"$MUSA_HOME/lib" -lmusart -lpthread -o check-pairs
        (set -o noclobber; ./check-pairs > "$S4_CHECK_PAIRS")
    fi
)
cp -n "$work/tensor/candidate.so" "$out"
cmp "$work/tensor/candidate.so" "$out"
sha256sum "$out"
