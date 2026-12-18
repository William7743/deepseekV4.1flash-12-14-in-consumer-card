"""Independent coding requests for fresh conversations."""

CASES = {
    "p01": """Write Python code for a function that expands a string containing decimal repetition counts followed by parenthesized text, such as 3(ab). Support nested groups and literal ASCII letters. Reject malformed expressions and zero counts with ValueError. Include executable tests for nested groups, plain text, empty input and unmatched parentheses. Return code only.""",
    "p02": """Write Rust code for a binary search function that returns the index of the first element greater than or equal to a target in a sorted integer slice. Return the slice length if no such element exists. Include unit tests for duplicates, empty input, targets outside the range and a target between elements. Return code only.""",
    "p03": """Write Go code for a function that reads records of the form name:score from an io.Reader, where score is a signed decimal integer. Return a map of total scores by name and an error for malformed records or read failures. Include package declarations and tests using string readers and a failing reader. Return code only.""",
    "p04": """Write TypeScript code for a synchronous event emitter with on, off and emit methods. Listeners receive a numeric value. Preserve registration order and allow the same listener to be registered twice. Removing a listener should remove all its registrations. Include executable tests for removal, duplicate listeners and changes during emission. Specify snapshot behavior in the implementation. Return code only.""",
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
