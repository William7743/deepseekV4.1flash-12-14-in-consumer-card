#!/usr/bin/env bash
# Same single-model, single-slot profile as the controlled comparison.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
cpu="${BUILD_DIR:?Select the host build}/bin/libggml-cpu.so.1"
dev="$here/../../tensor/libs4agent-prefill.so"
for knob in E35_CHAIN E36_HELP E40_PARK E44_PACK E47_AB E47_SUM; do grep -aqF "$knob" "$cpu"; done
for key in s47_ab_begin s47_ab_end; do grep -aqF "$key" "$dev"; done
for knob in "${!E35_@}" "${!E36_@}" "${!E38_@}" "${!E40_@}" "${!E42_@}" \
            "${!E43_@}" "${!E44_@}" "${!E47_@}" "${!E49_@}" \
            "${!E51_@}" "${!E52_@}" "${!E53_@}"; do
    if [[ -n "$knob" ]]; then unset "$knob"; fi
done
export INTERVAL_MODE=measured
unset S4_FLOW_WIDE
unset S4_PAIR_ROWS S4_PAIR_ROWS_CHECK S4_SUFFIX_AUDIT S4_SUFFIX_TRIM
unset S4_LAYOUT_FOUR S4_CORRECTION_ONLY S4_LAZY_SAMPLER
export E35_CHAIN=1 E36_HELP=1 E40_PARK=1 E44_PACK=1 E47_AB=1 E47_SUM=1
case "${ROUTED_FLOW_MODE:-measured}" in
    measured) ;;
    check) export E35_VERIFY=1 E44_VERIFY=1 E47_CHECK=1 ;;
    async|async-check|confidence|pass-cost)
        for k in E51_TAIL E51_POOL E52_AIO; do grep -aqF "$k" "$cpu"; done
        unset E52_CHECK E49_ROLLBACK E53_MIN
        export E51_TAIL=1 E51_POOL=1536 E52_AIO=1
        if [[ "$ROUTED_FLOW_MODE" == async-check ]]; then
            export E35_VERIFY=1 E44_VERIFY=1 E47_CHECK=1 E52_CHECK=1
        elif [[ "$ROUTED_FLOW_MODE" == pass-cost ]]; then
            source "$here/../pass-cost/profile.sh"
        elif [[ "$ROUTED_FLOW_MODE" == confidence ]]; then
            grep -aqF E53_MIN "$BUILD_DIR/bin/libllama-common.so.1"
            export E38_POLICY=3 E49_ROLLBACK=4 E53_MIN=78 S4_FLOW_WIDE=1
        fi
        ;;
    five)
        grep -aqF E38_POLICY "$BUILD_DIR/bin/libllama-common.so.1"
        export E38_POLICY=2 S4_FLOW_WIDE=1
        ;;
    *) echo 'Select measured, check, five, async, async-check, confidence or pass-cost' >&2; exit 2 ;;
esac
exec bash "$here/../switch-intervals/serve.sh"
