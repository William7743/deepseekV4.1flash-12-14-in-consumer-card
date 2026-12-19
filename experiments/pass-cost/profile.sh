# Sourced by experiments/routed-flow/serve.sh after clearing its experiment variables.
grep -aqF S4_PAIR_ROWS "$cpu"
grep -aqF S4_LAYOUT_FOUR "$BUILD_DIR/bin/libllama.so.1"
grep -aqF S4_CORRECTION_ONLY "$BUILD_DIR/bin/libllama-server-impl.so"
grep -aqF E53_MIN "$BUILD_DIR/bin/libllama-common.so.1"
unset S4_I17_CANDIDATES
if grep -aqF S4_I17_CANDIDATES "$BUILD_DIR/bin/libllama.so.1"; then
    case "${PASS_SCORE_SELECTOR:-current}" in
        as-tested) ;;  # explicit historical reproduction only
        alias) export S4_I17_CANDIDATES=1 ;;
        *) echo 'Legacy score selector detected. Rebuild the public stack or select as-tested or alias.' >&2; exit 2 ;;
    esac
else
    [[ "${PASS_SCORE_SELECTOR:-current}" == current ]] || exit 2
    grep -aqF S4_CONTINUATION "$BUILD_DIR/bin/libllama.so.1"
fi
export E38_POLICY=3 E49_ROLLBACK=5 E53_MIN=78 S4_FLOW_WIDE=1
export S4_LAYOUT_FOUR=1 S4_PAIR_ROWS=1 S4_LAZY_SAMPLER=1
export S4_CORRECTION_ONLY=1 S4_SUFFIX_AUDIT=1
case "${PASS_COST_MODE:-adaptive}" in
    adaptive) ;;
    verify-early)
        [[ "${S4_ROUTE68:-0}" = 1 ]] || exit 2
        export E35_VERIFY=1 E44_VERIFY=1 E47_CHECK=1 E52_CHECK=1
        export S4_PAIR_ROWS_CHECK=1
        ;;
    check)
        export E38_POLICY=2 E35_VERIFY=1 E44_VERIFY=1 E47_CHECK=1 E52_CHECK=1
        export S4_PAIR_ROWS_CHECK=1
        ;;
    five) export E38_POLICY=2 ;;
    nofollow) export E38_POLICY=2 S4_CORRECTION_ONLY=0 ;;
    *) echo 'Select adaptive, check, verify-early, five or nofollow' >&2; exit 2 ;;
esac

# The experimental DSpark policy uses the original native depth-five
# removal and permits a new draft immediately after a rejected suffix.
if [[ "${S73_MODE:-0}" =~ ^[12]$ && "${COMPUTE_MODE:-}" = fused ]]; then
    [[ "${PASS_COST_MODE:-adaptive}" = adaptive ]] || exit 2
    export S4_CORRECTION_ONLY=0
fi

# Only the cache calibration compares 24 direct reads in each process.
if [[ "${S75_AUDIT:-0}" = 1 && "${S74_GATE:-0}" = 1 && "${S73_MODE:-0}" = 1 &&
      "${COMPUTE_MODE:-}" = fused && "${PASS_COST_MODE:-adaptive}" = adaptive ]]; then
    grep -aqF S75_RESERVE "$cpu"
    export E52_CHECK=1
    if [[ "${S76_CHECK:-0}" = 1 ]]; then
        grep -aqF S76_PANEL "$cpu"
        export S4_PAIR_ROWS_CHECK=1
    fi
fi

# The wait experiment checks read bytes with the extra veto disabled.
if [[ "${S77_AUDIT:-0}" = 1 && "${S77_DMA:-0}" = 1 && "${S77_POLL:-0}" = 1 &&
      "${S76_VIEW:-0}" = 1 && "${S73_MODE:-0}" = 1 && "${COMPUTE_MODE:-}" = fused ]]; then
    grep -aqF S77_POLL "$cpu"
    export E52_CHECK=1
fi
