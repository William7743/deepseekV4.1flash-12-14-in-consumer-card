"""Independent coding requests for the rattle check."""

CASES = {
    "z01": (
        "Write Python code for a function that groups consecutive calendar dates into "
        "inclusive start and end pairs. Accept an iterable of datetime.date values, "
        "ignore duplicates and sort dates chronologically. Return an empty list for "
        "empty input. Include executable tests for gaps, duplicates and a leap day. "
        "Check the returned pairs. "
        "Return code only."
    ),
    "z02": (
        "Write Rust code for a function that evaluates a polynomial at an integer "
        "using coefficients ordered from constant term upward. Use checked i64 arithmetic "
        "and return None on overflow. An empty coefficient slice represents zero. "
        "Include unit tests for a constant, negative input, an empty slice and "
        "overflow. Return code only."
    ),
    "z03": (
        "Write Go code for a function that stably partitions an integer slice into "
        "negative and nonnegative values, in that order. Return a new slice and "
        "the index where nonnegative values begin. Preserve encounter order within "
        "both groups. Include package declarations and tests for empty input, mixed "
        "signs and zeros. Return code only."
    ),
}


def payload(key):
    return {
        "model": "DeepSeek-V4.1-Flash-1214-Q2_K_S",
        "messages": [{"role": "user", "content": CASES[key]}],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": 128,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": False,
    }
