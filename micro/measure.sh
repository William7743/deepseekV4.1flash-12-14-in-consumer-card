#!/bin/bash
set -eu
cd "$(dirname "$0")"
export LD_LIBRARY_PATH=/usr/local/musa/lib
mthreads-gmi -q |grep -A5 'FB Memory Spec'
./gpubw
g++ -O3 -std=c++17 -march=native -fopenmp cpu.cpp -o cpubw
for aff in "0-13" "32-45" "0-6 32-38"; do
 echo "CPU placement $aff"; OMP_PROC_BIND=true GOMP_CPU_AFFINITY="$aff" ./cpubw 14
done
