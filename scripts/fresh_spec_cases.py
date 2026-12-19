"""Independent coding requests for the specification check."""

CASES = {
    "j01": (
        "Write Python code for a function that applies stock adjustments to a dictionary. "
        "Each adjustment is a pair of product name and signed quantity. Return a new "
        "dictionary, removing products whose quantity reaches zero. Reject adjustments "
        "that would make stock negative with ValueError. Include executable tests for "
        "repeated products, removal and invalid adjustments. Return code only."
    ),
    "j02": (
        "Write Rust code for a function that pads a byte vector to a requested block "
        "size using zero bytes. Leave already aligned vectors unchanged. Return an error "
        "for a zero block size or a length calculation overflow. Include unit tests "
        "for empty input, aligned input, padding and invalid sizes. Return code only."
    ),
    "j03": (
        "Write Go code for a function that reads newline separated names from an "
        "io.Reader and returns their counts in a map. Trim surrounding whitespace and "
        "ignore empty lines. Propagate read errors. Include package declarations and "
        "tests using a final line without a newline, repeated names and a failing "
        "reader. Return code only."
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
