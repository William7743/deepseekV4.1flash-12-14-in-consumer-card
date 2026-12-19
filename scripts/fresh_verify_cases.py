"""Independent coding requests for the verify check."""

CASES = {
    "w01": (
        "Write Python code for a function that applies updates to a "
        "dictionary of string keys and values. Each update is a key and replacement "
        "value, with None meaning delete the key if present. Return a new dictionary "
        "without modifying the original. Include executable tests for repeated keys, "
        "deleting missing keys and empty updates. Return code only."
    ),
    "w02": (
        "Write Rust code for a function that checks whether an ASCII digit string "
        "passes the Luhn checksum. Reject empty strings and any non-digit characters. "
        "Starting from the right, double every second digit and subtract nine when "
        "the result exceeds nine. Include unit tests for valid, invalid and malformed "
        "inputs. Return code only."
    ),
    "w03": (
        "Write Go code for a function that summarizes HTTP status codes in a slice. "
        "Return counts for the five classes 1xx through 5xx in a fixed array, "
        "with index zero for 1xx. Return an error for codes outside "
        "100 through 599. Include package declarations and table-driven tests for "
        "empty input, mixed classes and invalid codes. Return code only."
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
