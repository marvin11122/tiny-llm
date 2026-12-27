# Ports of the GEMM engine
- `asm/` — SSE4.2 4x8 microkernel (from baremetal-neural-engine), C driver differential test. Semantics: C += A*B (alpha=1,beta=1), B packed Kx8 rows. `./run.sh`
- `lisp/` — Common Lisp (SBCL), full C=alpha*A*B+beta*C, zero-dim + mismatch tests. `./run.sh`
- `lean4/` — Lean4 kernel, exact Rat #eval + proved theorems (dot nil/zero, gemm alpha=0). Float only in #eval. `./run.sh` (needs elan PATH)
Each port is independently runnable; none replaces internal/model (Go remains canonical).
