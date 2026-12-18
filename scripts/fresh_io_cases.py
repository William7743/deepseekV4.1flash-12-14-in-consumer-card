"""Independent coding requests for fresh conversations."""

CASES = {
    "i01": """Write Python code for a function that combines overlapping closed integer intervals. Return a new list of pairs sorted by start. Intervals sharing an endpoint overlap, but adjacent intervals with a gap do not. Reject pairs whose start exceeds their end. Include executable tests for empty input, nested intervals, shared endpoints and invalid bounds. Verify the input remains unchanged. Return code only.""",
    "i02": """Write Rust code for a function that checks whether a string of brackets is balanced. Support parentheses, square brackets and braces. Return false for any other character or mismatched closing bracket. Include unit tests for empty input, nested brackets, incorrect nesting and unfinished opening brackets. Return code only.""",
    "i03": """Write Go code for a function that rotates an integer slice to the right by k positions in place. Negative k should rotate left. Handle empty slices and values of k larger than the slice length. Include package declarations and table-driven tests for both directions, zero and an empty slice. Use constant extra space. Return code only.""",
    "i04": """Write TypeScript code for a function that converts a positive safe integer into a spreadsheet column label using A through Z, followed by AA, AB and so on. Reject invalid numbers with an error. Include executable tests for the first column, transitions at Z and ZZ, and invalid input. Use a small assertion helper without external packages. Return code only.""",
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
