#!/bin/sh
set -e; cd "$(dirname "$0")"
gcc -O2 -msse4.2 -no-pie -o driver driver.c gemm_sse42.s -lm && ./driver
