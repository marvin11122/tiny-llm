.intel_syntax noprefix
.global gemm_micro_sse42_4x8
.text

# -----------------------------------------------------------------------------------
# gemm_micro_sse42_4x8(
#     const float* A,    // rdi: Pointer to Row 0 of Matrix A
#     const float* B,    // rsi: Pointer to Matrix B (packed panels)
#     float* C,          // rdx: Pointer to Row 0 of Matrix C
#     uint64_t K,        // rcx: Contraction dimension
#     uint64_t lda_bytes,// r8 : Row stride of A in bytes
#     uint64_t ldc_bytes // r9 : Row stride of C in bytes
# )
# Target: Intel Xeon X5650 (Westmere Microarchitecture, SSE4.2)
# Register Invariants:
#   xmm0..xmm7 : Accumulators (4 rows x 8 cols = 32 floats)
#   xmm8, xmm9 : Streaming packed elements of B (2x 128-bit)
#   xmm10..xmm15 : Broadcast and multiplication scratch
# Micro-op Invariants: Interleaved Port 0 (mulps) and Port 1 (addps)
# -----------------------------------------------------------------------------------

gemm_micro_sse42_4x8:
    push        rbp
    mov         rbp, rsp
    push        r12
    push        r13

    # Align stack to 16-byte boundary
    and         rsp, -16

    # Precompute Row pointers for Matrix A (M=4)
    mov         r10, rdi                # Row 0
    lea         r11, [r10 + r8]         # Row 1
    lea         r12, [r11 + r8]         # Row 2
    lea         r13, [r12 + r8]         # Row 3

    # Clear 8 Accumulator Registers
    xorps       xmm0, xmm0
    xorps       xmm1, xmm1
    xorps       xmm2, xmm2
    xorps       xmm3, xmm3
    xorps       xmm4, xmm4
    xorps       xmm5, xmm5
    xorps       xmm6, xmm6
    xorps       xmm7, xmm7

    test        rcx, rcx
    jz          .L_store_output

.L_k_unrolled_loop:
    # Prefetch cache line ahead in Matrix B stream
    prefetcht0  [rsi + 64]

    # Load 8 consecutive floats from Matrix B
    movups      xmm8, [rsi]             # B[k, 0..3]
    movups      xmm9, [rsi + 16]        # B[k, 4..7]

    # --- Row 0 Contraction ---
    movss       xmm10, dword ptr [r10]
    shufps      xmm10, xmm10, 0x00      # Broadcast A[0, k]
    movaps      xmm11, xmm10
    mulps       xmm10, xmm8             # Port 0 (mulps)
    mulps       xmm11, xmm9             # Port 0 (mulps)
    addps       xmm0,  xmm10            # Port 1 (addps)
    addps       xmm1,  xmm11            # Port 1 (addps)

    # --- Row 1 Contraction ---
    movss       xmm12, dword ptr [r11]
    shufps      xmm12, xmm12, 0x00      # Broadcast A[1, k]
    movaps      xmm13, xmm12
    mulps       xmm12, xmm8             # Port 0
    mulps       xmm13, xmm9             # Port 0
    addps       xmm2,  xmm12            # Port 1
    addps       xmm3,  xmm13            # Port 1

    # --- Row 2 Contraction ---
    movss       xmm14, dword ptr [r12]
    shufps      xmm14, xmm14, 0x00      # Broadcast A[2, k]
    movaps      xmm15, xmm14
    mulps       xmm14, xmm8             # Port 0
    mulps       xmm15, xmm9             # Port 0
    addps       xmm4,  xmm14            # Port 1
    addps       xmm5,  xmm15            # Port 1

    # --- Row 3 Contraction ---
    movss       xmm10, dword ptr [r13]
    shufps      xmm10, xmm10, 0x00      # Broadcast A[3, k]
    movaps      xmm11, xmm10
    mulps       xmm10, xmm8             # Port 0
    mulps       xmm11, xmm9             # Port 0
    addps       xmm6,  xmm10            # Port 1
    addps       xmm7,  xmm11            # Port 1

    # Step pointers along K
    add         r10, 4
    add         r11, 4
    add         r12, 4
    add         r13, 4
    add         rsi, 32                 # 8 floats * 4 bytes = 32 bytes

    dec         rcx
    jnz         .L_k_unrolled_loop

.L_store_output:
    # Write back accumulators to Matrix C (with row stride ldc)
    mov         rax, rdx

    # Row 0
    movups      xmm8, [rax]
    addps       xmm0, xmm8
    movups      [rax], xmm0
    movups      xmm9, [rax + 16]
    addps       xmm1, xmm9
    movups      [rax + 16], xmm1
    add         rax, r9

    # Row 1
    movups      xmm8, [rax]
    addps       xmm2, xmm8
    movups      [rax], xmm2
    movups      xmm9, [rax + 16]
    addps       xmm3, xmm9
    movups      [rax + 16], xmm3
    add         rax, r9

    # Row 2
    movups      xmm8, [rax]
    addps       xmm4, xmm8
    movups      [rax], xmm4
    movups      xmm9, [rax + 16]
    addps       xmm5, xmm9
    movups      [rax + 16], xmm5
    add         rax, r9

    # Row 3
    movups      xmm8, [rax]
    addps       xmm6, xmm8
    movups      [rax], xmm6
    movups      xmm9, [rax + 16]
    addps       xmm7, xmm9
    movups      [rax + 16], xmm7

    pop         r13
    pop         r12
    mov         rsp, rbp
    pop         rbp
    ret
