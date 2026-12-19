"""Independent coding requests for the compute check."""

CASES = {
    "k01": (
        "Write Python code for a function that parses a single CSV record into fields. "
        "Support commas inside quoted fields and doubled quotes as literal quotes. "
        "Reject malformed quoting with ValueError. Include executable tests for empty "
        "fields, embedded commas, escaped quotes and an unterminated quoted field. "
        "Return code only."
    ),
    "k02": (
        "Write Rust code for a function that decodes a percent-encoded byte string "
        "into UTF-8 text. Leave plus signs unchanged. Return an error for incomplete "
        "or invalid escapes and invalid UTF-8. Include unit tests for encoded spaces, "
        "multibyte text, a literal plus sign and malformed input. Return code only."
    ),
    "k03": (
        "Write Go code for a function that computes a capped exponential retry delay "
        "from a positive base duration, a maximum duration and a zero-based attempt. "
        "Avoid overflow even for large attempts. Return an error for invalid arguments. "
        "Include package declarations and table-driven tests for initial, capped, "
        "overflow and invalid cases. Return code only."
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
