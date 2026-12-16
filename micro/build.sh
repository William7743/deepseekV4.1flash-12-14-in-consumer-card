#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH=/usr/local/musa/bin:/usr/local/bin:/usr/bin:/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib
mcc -O3 -x musa -mtgpu --cuda-gpu-arch=mp_22 -std=c++17 -I/usr/local/musa/include -L/usr/local/musa/lib bw.mu -lmusart -o gpubw
