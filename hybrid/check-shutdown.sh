#!/usr/bin/env bash
# Start one private process and require both successful generation and a clean exit.
set -euo pipefail
umask 077
ulimit -c 0
repo="$(cd "$(dirname "$0")/.." && pwd)"
export PORT="${PORT:-18082}"
cfg="${1:-hybrid}"
[[ "$cfg" == hybrid || "$cfg" == hybrid-wide ]] || exit 2
log="${LOG:-$repo/results/shutdown-$cfg-$(date +%Y%m%d-%H%M%S).log}"
mkdir -p "$(dirname "$log")"
if [[ -e "$log" ]]; then echo "Log file exists" >&2; exit 2; fi
python3 - "$PORT" <<'PY'
import socket, sys
with socket.socket() as probe:
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    probe.bind(("127.0.0.1", int(sys.argv[1])))
PY
bash "$repo/scripts/serve.sh" "$cfg" >"$log" 2>&1 &
service=$!
cleanup() {
    local result=$? status=0
    trap - EXIT
    if kill -0 "$service" 2>/dev/null; then kill -TERM "$service" || :; fi
    wait "$service" || status=$?
    echo "Requests exit $result, server exit $status. Log $log"
    if (( result != 0 )); then exit "$result"; fi
    if (( status != 0 )); then exit "$status"; fi
    grep -q 'S4 split initialized' "$log"
    grep -q 'S4 hybrid resources released before backend shutdown' "$log"
    echo 'PASS'
}
trap cleanup EXIT
python3 - "$PORT" "$service" <<'PY'
import json, os, sys, time, urllib.request
url = "http://127.0.0.1:" + sys.argv[1]
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
for _ in range(120):
    os.kill(int(sys.argv[2]), 0)
    try:
        with opener.open(url + "/health", timeout=2) as response:
            if json.load(response)["status"] == "ok":
                break
    except OSError:
        pass
    time.sleep(1)
else:
    raise SystemExit("Model startup timed out")
for prompt, answer in [("Return the single digit equal to two plus two.", "4"),
                       ("Name the capital of France. Give only its name.", "Paris")]:
    body = dict(model="DeepSeek-V4.1-Flash-1214-Q2_K_S", temperature=0.0, seed=42,
                messages=[dict(role="user", content=prompt)], max_tokens=8)
    req = urllib.request.Request(url + "/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
    with opener.open(req, timeout=180) as response:
        doc = json.load(response)
    if doc["choices"][0]["message"]["content"].strip().rstrip(".") != answer:
        raise SystemExit("Unexpected answer in the shutdown check")
    print("Answer verified, generated", doc["usage"]["completion_tokens"], "tokens")
PY
