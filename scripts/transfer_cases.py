"""Independent single-user coding requests for the transfer check."""

CASES = {
    "n01": """Write Python code for a bounded LRU cache with get and put methods using only the standard library. Evict the least recently used key when full. Include executable tests for updating a key, a missing key and eviction. Reject nonpositive capacity. Return code only.""",
    "n02": """Write Rust code for an iterator over overlapping pairs of adjacent elements in a slice, without copying elements. Include unit tests for empty, singleton and three-element slices. Support non-Copy element types and return references with appropriate lifetimes. Return code only.""",
    "n03": """Write TypeScript code for a binary search tree of numbers with insert, contains and delete operations. Ignore duplicate insertions. Deletion must handle leaves, nodes with one child and nodes with two children. Provide an inorder traversal that returns a new sorted array. Include executable tests that delete the root when it has two children, delete an absent value and insert duplicates. Use a small assertion helper and avoid external packages. Keep the tree valid after each operation. Return code only.""",
    "n04": """Write Go code for a fixed-capacity ring buffer of integers with methods Push and Pop. Push should return false when the buffer is full and leave its contents unchanged. Pop should return the oldest value and a boolean indicating success. Reject nonpositive capacity in the constructor. Include a Go test function covering wraparound, full and empty states, and reuse after draining. The buffer is intended for a single goroutine, so synchronization is unnecessary. Include package and import declarations. Return code only.""",
    "n05": """Write C++17 code for an in-memory scheduler of tasks with integer identifiers and integer due times. Provide operations to add a task, cancel a task by identifier, and pop the next task whose due time is at or before a supplied time. Tasks with equal due times must be popped in insertion order. Reject an identifier already pending. A canceled identifier can be added again, and its new insertion order must be respected. Design the scheduler so that canceled tasks cannot accidentally reappear after an identifier is reused. Return an optional identifier when popping, and a boolean for adding or canceling. Include a standalone test program exercising equal times, cancellation, reuse, a future task and an empty scheduler. Use standard library facilities and include all required headers. Return code only.""",
    "n06": """Write Python code for a dependency graph that accepts a mapping from task names to iterables of prerequisite task names. Implement a function returning a deterministic topological order, choosing the alphabetically smallest available task at each step. Treat names appearing only as prerequisites as tasks with no prerequisites of their own. Ignore duplicate prerequisite entries. If the graph contains a cycle, raise a custom exception carrying a list of task names forming a real directed cycle, with the first name repeated at the end. Define the direction of edges consistently and ensure the reported cycle follows those edges. Avoid recursion so long chains work within ordinary interpreter limits. Include executable unit tests for an empty graph, independent tasks, a diamond dependency, a prerequisite-only task, a self-cycle and a longer cycle. Check the validity of the reported cycle against the input graph. Use only the standard library. Return code only.""",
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
