# Changelog
## v1.0.0
- Go transformer trainer + sampler CLIs (stdlib core, optional cgo SSE4.2 GEMM).
- Cache-blocked GEMM with scalar reference, differential/edge tests, benchmarks (PERFORMANCE.md).
- SSE4.2 4x8 microkernel port, Common Lisp port, Lean4 port with proved theorems (ports/).
- CI: go vet/test (cgo on/off), race, ASM/Lisp/Lean ports.
