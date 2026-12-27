#!/bin/sh
set -e; cd "$(dirname "$0")"; sbcl --non-interactive --load gemm.lisp
