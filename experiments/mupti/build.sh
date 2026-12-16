#!/usr/bin/env bash
umask 077
set -eu
cd "$(dirname "$0")"
export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
export LD_LIBRARY_PATH="$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}"
g++ -O3 -std=c++17 -I"$MUSA_HOME/include" -fPIC -shared record.cpp -L"$MUSA_HOME/lib" -Wl,-z,defs -lmupti -o librecord.so
"$MUSA_HOME/bin/mcc" -O3 -std=c++17 -mtgpu --cuda-gpu-arch=mp_22 -I"$MUSA_HOME/include" -L"$MUSA_HOME/lib" -L. test.mu -lmusart -lrecord -o test
"$MUSA_HOME/bin/mcc" -O3 -std=c++17 -mtgpu --cuda-gpu-arch=mp_22 -I"$MUSA_HOME/include" -L"$MUSA_HOME/lib" -L. test-graph.mu -lmusart -lrecord -o test-graph
