#!/bin/bash
set -eu
export PATH=/usr/local/musa/bin:/usr/local/bin:/usr/bin:/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib
cd "$(dirname "$0")"
mcc -Od3 -std=c++17 -x musa -mtgpu --cuda-gpu-arch=mp_22 -fPIC -shared -I/usr/local/musa/include -L/usr/local/musa/lib q8.mu -lmusart -o libs4bridge.so
