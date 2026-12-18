"""Independent coding requests for the first task after a long conversation."""

CASES = {
    "u01": """Write Python code for a function that transposes a rectangular grid of strings into a new grid. Return an empty list for an empty grid and raise ValueError for ragged rows. Include tests for empty, rectangular and ragged inputs. Return code only.""",
    "u02": """Write Rust code for a function that returns the first character occurring exactly once in a string, or None if there is none. Iterate over Unicode scalar values. Include unit tests for empty input, repeated characters and non-ASCII characters. Return code only.""",
    "u03": """Write Go code for a function that parses a duration in the form HH:MM:SS into total seconds as an int. Require exactly two decimal digits per field, with minutes and seconds between 00 and 59. Hours may range from 00 to 99. Return an error for invalid input. Include package and import declarations and table-driven tests for valid boundaries, missing fields, invalid digits and out-of-range values. Return code only.""",
    "u04": """Write TypeScript code for a function that takes an array of objects with numeric id and string name fields and groups them by the first Unicode code point of name. Use a Map from string to arrays of objects, preserving encounter order within each group and the order in which groups first appear. Use the empty string as the key for an empty name. Leave the input unchanged. Include executable tests for repeated initials, an empty name and a supplementary Unicode character. Use a small assertion helper without external packages. Return code only.""",
}


def payload(case_id):
    """Return a fresh independent chat request for the named case."""
    return {
        "model": "DeepSeek-V4.1-Flash-1214-Q2_K_S",
        "messages": [{"role": "user", "content": CASES[case_id]}],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": 128,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": False,
    }
