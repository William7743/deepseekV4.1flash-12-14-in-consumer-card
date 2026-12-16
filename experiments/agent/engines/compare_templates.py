"""Compare locally applied templates and token IDs without storing rendered messages."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'scripts'))
from agentx_pair import load_requests
from agentx_session import post


def inspect(port, messages):
    template = post(port, '/apply-template', dict(messages=messages))['prompt']
    tokens = post(port, '/tokenize', dict(content=template, add_special=False, parse_special=True))['tokens']
    return template, tokens


def compare(messages, reference, candidate):
    text, ids = inspect(reference, messages)
    other, other_ids = inspect(candidate, messages)
    return dict(reference_count=len(ids), candidate_count=len(other_ids),
                same_text=text == other, same_ids=ids == other_ids,
                reference_sha256=hashlib.sha256(text.encode()).hexdigest(),
                candidate_sha256=hashlib.sha256(other.encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--reference', type=int, default=18081)
    parser.add_argument('--candidate', type=int, default=18083)
    args = parser.parse_args()
    for req in load_requests(args.raw)[0]:
        print(json.dumps(compare(req['messages'], args.reference, args.candidate)))


if __name__ == '__main__':
    main()
