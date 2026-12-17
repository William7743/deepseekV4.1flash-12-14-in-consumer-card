"""Fixed, locally authored coding prompts for development and blind evaluation."""

DEV = {
    "d01": """Write a Python function group_runs(values) that groups consecutive equal strings into (value, count) pairs. Preserve order and accept any iterable. Include tests for empty input, repeated values separated by another value, and a generator. Explain the time and space costs.""",
    "d02": """Implement a C++17 function split_once(std::string_view s, char delimiter) returning a pair of strings split at the first delimiter. If absent, return the whole string and an empty second string. Include examples covering a leading delimiter and multiple delimiters, and explain ownership of the returned values.""",
    "d03": """Write a Go function that takes a slice of integers and returns a new slice containing only the first occurrence of each value, in input order. Do not modify the input. Include table-driven tests for nil, duplicates and negative values. Explain the complexity.""",
    "d04": """Implement a Rust function parse_port(s: &str) -> Result<u16, String> that trims surrounding whitespace and accepts decimal ports from 1 through 65535 only. Include tests for zero, overflow and invalid text. Explain how errors are handled.""",
    "d05": """Write a PostgreSQL query for a table page_views(session_id, viewed_at timestamptz). Return each session with its first and last view and elapsed seconds, excluding sessions with fewer than two views. Include sessions whose views have identical timestamps. Order by elapsed seconds descending and session_id ascending. Explain the aggregation and how null timestamps are treated. Assume session_id is non-null and state your choice for null timestamps. Use fractional seconds where appropriate. For a session with two valid timestamps 1.5 seconds apart and one null timestamp, describe the expected output. Explain whether counting rows and counting timestamps give the same result after your filtering.""",
    "d06": """Write a POSIX shell script that accepts a directory argument and prints the names of regular files directly inside it whose names end in .log. Handle spaces and leading hyphens safely. Report invalid arguments on stderr with a nonzero status. Show how to invoke it and explain the quoting choices. Avoid relying on GNU-only options. Include hidden files such as .audit.log, and skip directories even when their names end in .log. Define whether symbolic links to regular files are included. Show a small example directory and the expected output, without assuming a particular sort order.""",
    "d07": """Implement a TypeScript function summarize(items: { tag: string; bytes: number }[]) that returns an array of tag totals sorted by descending bytes, then alphabetically by tag using ordinary string comparison. Reject negative or non-finite sizes with an error. Do not mutate the input. Provide tests for ties, empty input and invalid sizes, and explain the ordering. Return objects with tag and bytes fields. Tags are case sensitive and may be empty strings. Include a test in which a tag appears more than once and another tag has the same total. Use a simple assertion helper if no test framework is available.""",
    "d08": """Write a Python context manager atomic_text(path) that writes UTF-8 text to a temporary file in the destination directory and replaces the destination only after the body succeeds. Clean up the temporary file on failure. Include tests for successful replacement and an exception in the body. Explain what atomic replacement guarantees and what durability it does not guarantee. The context manager should yield a writable text stream. Assume the parent directory already exists. Test with a destination containing old text and verify that an exception leaves that text intact. Also explain what happens if the replacement operation itself raises an exception.""",
    "d09": """Fix the following Python pagination helper. It must yield every item exactly once, even when the final page is full. The fetch function accepts an integer offset and limit and returns a list. Empty pages indicate the end. Show corrected code and tests using a fake fetch, including empty data and an exact multiple of the page size. Reject a nonpositive page size before making any request. Explain the bug and why the loop terminates.

def iterate(fetch, size):
    offset = 0
    while True:
        page = fetch(offset, size)
        if len(page) < size:
            return
        yield from page
        offset += size

The caller may stop consuming the iterator early. Keep fetching lazy and avoid accumulating all results in memory. Describe the expected fetch offsets for four items with size two. The service returns at most the requested number of items and never changes the underlying dataset during iteration. For example, a fetch over ["a", "b", "c"] with size two returns ["a", "b"] at offset zero and ["c"] at offset two. Show how a test can record calls and verify that creating the iterator alone does not call fetch.""",
    "d10": """Repair this C++17 function that is intended to remove all empty strings from a vector in place. Explain the failure mode and give a corrected implementation. Include a small test program with adjacent empty strings, no empty strings and an empty vector. Preserve the relative order of remaining strings and avoid quadratic repeated shifting if possible.

#include <string>
#include <vector>
void remove_empty(std::vector<std::string>& values) {
    for (auto it = values.begin(); it != values.end(); ++it) {
        if (it->empty()) values.erase(it);
    }
}

The public function signature must stay the same. The caller may reuse the vector after the call. Include the necessary headers for your implementation and tests, and mention the time complexity in terms of the number of elements. For example, the input {"", "red", "", "", "blue"} should become {"red", "blue"}. Explain what happens to an iterator after erasing an element and why incrementing an invalid iterator is unsafe. The tests should compare the entire resulting vector to the expected vector so that ordering is checked as well.""",
    "d11": """Implement the missing behavior in this TypeScript parser. It reads lines of the form KEY=value and returns a Map. Split only at the first equals sign, trim the key and value, ignore blank lines and lines whose first nonspace character is #. Reject a missing equals sign or an empty key with an error that includes the one-based line number. Later entries replace earlier entries. Show the implementation and tests for values containing equals signs, duplicate keys, comments and malformed input.

export function parseSettings(text: string): Map<string, string> {
  const result = new Map<string, string>();
  // implement parsing here
  return result;
}

Input may use LF or CRLF line endings. An empty value is valid. Inline # characters belong to the value. Explain how your implementation preserves these rules and how the caller can identify a bad line. For example, lines HOST = example.org, TOKEN=a=b#c and HOST=local should produce two entries, with HOST equal to local and TOKEN equal to a=b#c. Include a test with a blank line before a malformed entry to verify that line numbering still matches the original input.""",
    "d12": """Write a Go function that repairs the following concurrency pattern. The goal is to process every input with at most workers concurrent calls to work, return results in input order, and stop cleanly if the context is canceled. Assume work respects cancellation and returns promptly when canceled. Return an error for a nonpositive worker count. Include the function, a test for ordering with unequal processing times, and a test for cancellation. Explain ownership of channels and how goroutines exit.

type Result struct { Value int; Err error }
// work has type func(context.Context, int) (int, error)
// Desired signature:
// func Process(ctx context.Context, input []int, workers int,
//     work func(context.Context, int) (int, error)) ([]Result, error)

Individual work errors belong in their corresponding Result. On cancellation return the context error and any completed results in their original positions within a full-length result slice. Explain how unfinished positions are represented and how you avoid data races. In the ordering test, arrange for the first item to take longer than the second and verify the final slice still matches input order. In the cancellation test, use a channel to signal that work has started before canceling. Avoid relying on arbitrary sleeps to establish cancellation timing.""",
}

HELDOUT = {
    "h01": """Write a Python function chunks(items, size) that lazily yields lists of at most size elements from any iterable. Reject a nonpositive size. Include tests for empty input, a partial final chunk and a generator. Explain why the function need not store the whole input.""",
    "h02": """Implement a C++17 function count_lines(std::string_view text) that counts lines separated by newline characters. Empty text has zero lines, and a final newline does not create an extra line. Include examples for blank lines and an unterminated final line. Explain the boundary cases.""",
    "h03": """Write a Go function that reverses the order of words in a string, treating runs of Unicode whitespace as separators and joining words with single spaces. Include tests for empty input, tabs and non-ASCII words. Explain which aspects of the original spacing are preserved.""",
    "h04": """Implement a Rust function median(values: &[i32]) -> Option<f64> without modifying the input. Return None for an empty slice and handle even lengths without integer overflow. Include tests for negative values and extreme integers. Explain your approach and its complexity.""",
    "h05": """Write a PostgreSQL query for a table shipments(region text, shipped_at timestamptz, weight_kg numeric). For each region and UTC calendar day, return the total weight and number of shipments. Include only days with at least three shipments and order by day then region. Assume weight and shipped_at are non-null. Explain how the UTC day is derived and how the group filter works.""",
    "h06": """Write a POSIX shell script that reads a text file path from its single argument and prints the number of lines containing the literal string ERROR. Treat a missing or unreadable file as an error with a nonzero exit status. Handle paths with spaces or leading hyphens. Show invocation examples and explain how you handle no matching lines. Avoid GNU-only options.""",
    "h07": """Implement a TypeScript function diffCounts(before: string[], after: string[]) that returns a Map from each changed string to its count difference, calculated as after minus before. Omit zero differences. Preserve case and do not modify either input. Include tests for repeated strings, removals and identical inputs. Explain the expected time complexity.""",
    "h08": """Write a Python function read_config(path) that loads a JSON file and validates that it contains a nonempty string name and a positive integer workers. Reject booleans as workers and provide useful errors for missing or invalid fields. Include tests using temporary files for valid data, malformed JSON and invalid workers. Explain which errors propagate from file access.""",
    "h09": """Fix this Python helper that is intended to return the longest prefix of a sequence whose sum does not exceed a budget. Inputs are nonnegative integers and the budget is nonnegative. Return a new list and leave the input unchanged. Explain the bug, provide corrected code and include tests for an empty sequence, an exact fit, and a first item over budget.

def take_within(values, budget):
    result = []
    total = 0
    for value in values:
        total += value
        if total >= budget:
            break
        result.append(value)
    return result

Zero values are allowed, including after the budget has been reached exactly. Explain why the corrected loop must continue past zero values when the total equals the budget. State the worst-case complexity. For example, with values [2, 0, 3, 0, 1] and budget 5, the result must be [2, 0, 3, 0]. Include this case in the tests and verify that the original list remains unchanged. You may assume the input is a finite sequence and all values satisfy the stated preconditions.""",
    "h10": """Repair this C++17 routine that appends a copy of the first element to a vector. The argument may be empty, in which case the function should do nothing. Explain why taking a reference to the first element before appending can be problematic, and provide a safe implementation. Include a test program for an empty vector and a nonempty vector, including a case where capacity is exhausted.

#include <string>
#include <vector>
void repeat_first(std::vector<std::string>& values) {
    const std::string& first = values[0];
    values.reserve(values.size() + 1);
    values.push_back(first);
}

Keep the public signature unchanged. Include any necessary headers and explain how your implementation deals with vector reallocation and the lifetime of the copied string. For the input {"alpha", "beta"} the result should be {"alpha", "beta", "alpha"}. In the test that exhausts capacity, fill the vector until its size equals its current capacity before calling the function. Avoid assuming that a particular reserve request gives an exact capacity.""",
    "h11": """Implement the missing behavior in this TypeScript parser. It reads a comma-separated sequence of integer ranges such as 2-5,9-9 and returns an array of objects with start and end numbers. Trim whitespace around each range. Accept only nonnegative safe integers with start no greater than end. Reject empty entries and malformed ranges with an error identifying the one-based entry number. An entirely blank input returns an empty array. Show code and tests for valid ranges, reversed bounds, trailing commas and unsafe integers.

type Range = { start: number; end: number };
export function parseRanges(input: string): Range[] {
  // implement parsing here
  return [];
}

Whitespace around the hyphen is permitted. Explain how you distinguish malformed text from numbers that exceed the safe integer limit. For example, " 2 - 5 , 9-9 " should return two objects in that order. A string such as "1-2,,4-5" should identify entry 2 as invalid. Accept decimal digits only, and reject signs, fractions and exponent notation. Include a test near Number.MAX_SAFE_INTEGER and explain why checking the parsed value matters.""",
    "h12": """Implement a Go function that merges a collection of sorted integer channels into one sorted output channel. Each input channel is individually sorted and may close at any time. The output must preserve duplicates and close when all inputs are exhausted. Support context cancellation while waiting for an input or sending output. Assume each producer eventually stops on cancellation. Provide the function and tests for empty inputs, duplicate values and cancellation. Explain the buffering and channel ownership decisions.

// Desired signature:
// func Merge(ctx context.Context, inputs ...<-chan int) <-chan int

The implementation must produce values incrementally and should avoid reading all inputs into memory. A slow input may delay the next output because its next value is unknown. Explain why that delay can be necessary to maintain global ordering and how the implementation handles an input that closes before producing any values. For example, streams containing [1, 4, 4] and [2, 4, 7] should yield [1, 2, 4, 4, 4, 7]. Use cancellation-aware operations in the tests so a failed assertion cannot leave a producer blocked forever. Describe the auxiliary space in terms of the number of inputs.""",
}


def payload(case_id):
    """Return an independent chat request for the named case."""
    prompt = DEV[case_id] if case_id in DEV else HELDOUT[case_id]
    return {
        "model": "DeepSeek-V4.1-Flash-1214-Q2_K_S",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": 128,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": False,
    }
