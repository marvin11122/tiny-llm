# GEMM Engine — Measured Report
Env: Go 1.24.4 linux/amd64, Intel Xeon X5650 @2.67GHz. No other callers of Matmul/Dot/MatVec in repo (grep verified); signatures preserved from previous iteration.
Method: go test -bench . -benchmem -benchtime {20,50,100}x, same seeded data, 0 allocs.
|case|Blocked|Scalar|Speedup|GFLOPS blocked|
|128^3|5.34ms|5.38ms|1.01x|0.79|
|512^3|336.5ms|496.8ms|1.48x|0.80|
Previous 4x8 register kernel: 9.05-10.47ms @128^3 (slower than scalar 5.35ms) — replaced by cache-blocked i-k-j (32/64 -> tuned 16,32,32 over trials 8..128).
SIMD: grep of -gcflags=-S output for VINSERT/VMOVUPS/VPADD = 0 hits => NO SIMD claim. Pure Go, compiler may scalarize.
Limitations: no packing, no FMA intrinsics, no goroutine parallelism, block sizes tuned only on this CPU.
Reproduce: gofmt -w . && go vet ./... && go test ./... && go test -race ./... && go build ./... && go test ./internal/model -run xxx -bench . -benchmem

## Update: SSE4.2 microkernel (from /home/eeee/baremetal-neural-engine/gemm_sse42.s design)
4x8 tile, SSE intrinsics via cgo (-msse4.2 -mno-avx), runtime __builtin_cpu_supports("sse4.2") gate, blocked/scalar fallback for remainders & non-amd64/no-cgo. objdump: mulps/addps present (24 hits in train binary).
Measured (30x, Xeon X5650): 128^3 blocked(SSE) 0.48ms vs scalar 6.76ms (~14x, 8.8 GFLOPS); 512^3 49.3ms vs 532.5ms (~10.8x, 5.4 GFLOPS). Differential tests pass incl. odd sizes via fallback.
