#!/bin/bash
set -eu
cd "$(dirname "$0")"
export LD_LIBRARY_PATH=$PWD:/usr/local/musa/lib
g++ -std=c++17 -O3 -march=native test.cpp -L. -L/usr/local/musa/lib -ls4bridge -lmusart -o test
./test
