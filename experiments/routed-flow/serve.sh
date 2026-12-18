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
            "${!E43_@}" "${!E44_@}" "${!E47_@}" "${!E49_@}"; do
    if [[ -n "$knob" ]]; then unset "$knob"; fi
done
export INTERVAL_MODE=measured
unset S4_FLOW_WIDE
export E35_CHAIN=1 E36_HELP=1 E40_PARK=1 E44_PACK=1 E47_AB=1 E47_SUM=1
case "${ROUTED_FLOW_MODE:-measured}" in
    measured) ;;
    check) export E35_VERIFY=1 E44_VERIFY=1 E47_CHECK=1 ;;
    five)
        grep -aqF E38_POLICY "$BUILD_DIR/bin/libllama-common.so.1"
        export E38_POLICY=2 S4_FLOW_WIDE=1
        ;;
    *) echo 'Select measured, check or five' >&2; exit 2 ;;
esac
exec bash "$here/../switch-intervals/serve.sh"
