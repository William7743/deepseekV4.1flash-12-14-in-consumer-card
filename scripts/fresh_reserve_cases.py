"""Independent coding requests for the reserve check."""

CASES = {
    "y01": (
        "Write Python code for a function that orders tasks by dependency. Accept a "
        "dictionary mapping task names to sets of prerequisite names. Always choose "
        "the alphabetically smallest available task. Raise ValueError for unknown "
        "prerequisites or cycles. Include executable tests for branching dependencies, "
        "independent tasks and a cycle. Return code only."
    ),
    "y02": (
        "Write Rust code for a function that subtracts one closed integer interval "
        "from another. Accept pairs of i32 endpoints and return a vector of remaining "
        "intervals in ascending order. Reject reversed endpoints with an error. "
        "Avoid overflow at integer limits. Include unit tests for disjoint, contained "
        "and fully covering intervals. Return code only."
    ),
    "y03": (
        "Write Go code for a function that assigns the smallest available positive "
        "integer identifier to each request in a sequence. A request is either "
        "allocate or release an active identifier. Return assigned identifiers and "
        "an error for invalid releases. Include package declarations and tests "
        "for reuse, exhaustion of active identifiers and invalid releases. Return code only."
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
