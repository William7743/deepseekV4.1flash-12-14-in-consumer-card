"""Independent single-user follow-up. Compare submission threads on a new question."""

def payload():
    return {
        "model": "DeepSeek-V4.1-Flash-1214-Q2_K_S",
        "messages": [{"role": "user", "content": (
            "Write Go code for a function that converts a positive integer to the column "
            "label used by spreadsheets, with 1 mapped to A and 27 mapped to AA. "
            "Reject zero and negative inputs. Include table-driven tests covering "
            "edge cases at transitions from one letter to two and from two to three. "
            "Return code only."
        )}],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": 128,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": False,
    }
