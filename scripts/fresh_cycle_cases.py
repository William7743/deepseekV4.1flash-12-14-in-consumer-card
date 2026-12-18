"""Independent coding requests for fresh conversations."""

CASES = {
    "v01": """Write Python code for a function that merges two sorted lists of integers into a new sorted list. Preserve duplicates and leave both inputs unchanged. Use a linear scan. Include executable tests for empty inputs, interleaved values and repeated values. Return code only.""",
    "v02": """Write Rust code for a function that counts consecutive runs of equal integers in a slice. Return a vector of pairs containing each value and its run length, in encounter order. Include unit tests for an empty slice, alternating values and repeated runs. Return code only.""",
    "v03": """Write Go code for a function that receives a slice of integers and returns the length of the longest contiguous segment whose values are strictly increasing. Return zero for an empty slice. Use a single pass and leave the input unchanged. Include package and import declarations as needed, and table-driven tests covering empty input, a single element, equal neighbors, a decreasing sequence and an increasing segment in the middle. Return code only.""",
    "v04": """Write TypeScript code for a function that accepts an array of objects with a string category and a numeric score. Return an array containing one object per category with fields category, count and average. Preserve the order in which categories first appear. Compute averages using all scores in each category, including negative scores. Leave the input unchanged and return an empty array for empty input. Include executable tests for repeated categories, distinct categories, negative scores and empty input. Use a small assertion helper without external packages. Return code only.""",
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
