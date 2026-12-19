"""First-exposure prompts for the S4000 read timing experiment."""

CASES = {
    "q01": (
        "Write Python code for a function that evaluates a sequence of postfix integer "
        "expressions. Support +, -, * and integer division truncated toward zero without "
        "floating point. Reject invalid stack depth. Include tests for negative division, "
        "extra operands and an empty expression. Return code only."
    ),
    "q02": (
        "Write Rust code for a function that converts an RGB color written as a string "
        "into a tuple of three bytes. Accept #RGB and #RRGGBB, ignoring ASCII case. "
        "Return an error on other lengths, non-hex characters or a missing prefix. "
        "Include tests for shorthand, uppercase, Unicode and an empty string. Return code only."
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
