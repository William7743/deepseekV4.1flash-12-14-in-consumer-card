"""Independent coding requests for the wait check."""

CASES = {
    "x01": (
        "Write Python code for a function that splits an integer number of cents "
        "equally among a positive number of recipients. Return a list of shares "
        "whose sum equals the original amount, assigning leftover cents to the "
        "earliest recipients. Reject negative amounts and nonpositive counts with "
        "ValueError. Include tests for exact division, remainders and "
        "invalid arguments. Return code only."
    ),
    "x02": (
        "Write Rust code for a function that converts a positive integer to a "
        "Roman numeral using the standard subtractive notation. Accept values "
        "from one through 3999 and return None outside that range. Return an "
        "owned string inside Some for valid values. Include unit tests for "
        "subtractive pairs, repeated symbols and both boundaries. Return code only."
    ),
    "x03": (
        "Write Go code for a function that calculates the next departure time "
        "from a sorted daily timetable of departure minutes. Given now, return the "
        "next departure as minutes since today's midnight, allowing values above "
        "1439. Return an error for an empty timetable. Include "
        "package declarations and table-driven tests for exact matches and overnight "
        "wraps. Return code only."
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
