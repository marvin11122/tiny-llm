//go:build amd64 && cgo

package model

/*
#cgo CFLAGS: -O3 -msse4.2 -mno-avx
#include <immintrin.h>
#include <stdint.h>
// 4x8 microkernel: Ctile(4x8) += alpha * A(4xK, lda) * B(Kx8 packed rows,ldb)
static int cpu_has_sse42(void){ __builtin_cpu_init(); return __builtin_cpu_supports("sse4.2"); }
static void gemm_4x8_sse(const float* A, const float* B, float* C,
                        long K, long lda, long ldb, long ldc, float alpha) {
    __m128 acc[4][2];
    for (int i=0;i<4;i++){ acc[i][0]=_mm_setzero_ps(); acc[i][1]=_mm_setzero_ps(); }
    for (long k=0;k<K;k++) {
        __m128 b0=_mm_loadu_ps(B+k*ldb), b1=_mm_loadu_ps(B+k*ldb+4);
        for (int i=0;i<4;i++) {
            __m128 av=_mm_set1_ps(alpha*A[i*lda+k]);
            acc[i][0]=_mm_add_ps(acc[i][0], _mm_mul_ps(av,b0));
            acc[i][1]=_mm_add_ps(acc[i][1], _mm_mul_ps(av,b1));
        }
    }
    for (int i=0;i<4;i++) {
        float* crow=C+i*ldc;
        _mm_storeu_ps(crow,   _mm_add_ps(_mm_loadu_ps(crow),   acc[i][0]));
        _mm_storeu_ps(crow+4, _mm_add_ps(_mm_loadu_ps(crow+4), acc[i][1]));
    }
}
*/
import "C"
import "unsafe"

var hasSSE42 = C.cpu_has_sse42() != 0

// matmulSSE handles full 4x8 tiles; returns false if not applicable.
func matmulSSE(c, a, b []float32, m, n, k int, alpha, beta float32) bool {
	if !hasSSE42 || m%4 != 0 || n%8 != 0 {
		return false
	}
	if beta == 0 {
		clear(c)
	} else if beta != 1 {
		for i := range c {
			c[i] *= beta
		}
	}
	if alpha == 0 || k == 0 {
		return true
	}
	for ii := 0; ii < m; ii += 4 {
		for jj := 0; jj < n; jj += 8 {
			C.gemm_4x8_sse(
				(*C.float)(unsafe.Pointer(&a[ii*k])), (*C.float)(unsafe.Pointer(&b[jj])),
				(*C.float)(unsafe.Pointer(&c[ii*n+jj])),
				C.long(k), C.long(k), C.long(n), C.long(n), C.float(alpha))
		}
	}
	return true
}
