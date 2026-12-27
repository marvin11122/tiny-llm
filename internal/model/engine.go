package model

// GEMM: C = alpha*A*B + beta*C, row-major. A MxK, B KxN, C MxN.
func checkDims(m, n, k int, c, a, b []float32) {
	if m < 0 || n < 0 || k < 0 {
		panic("negative dimension")
	}
	// overflow guard for every product (int64: dims are int, product of two
	// non-negative ints up to 2^31-1 fits in int64 before comparison)
	for _, pr := range [][2]int64{{int64(m), int64(n)}, {int64(m), int64(k)}, {int64(k), int64(n)}} {
		if pr[0] > 0 && pr[1] > (1<<62)/pr[0] {
			panic("dimension overflow")
		}
	}
	if len(c) != m*n || len(a) != m*k || len(b) != k*n {
		panic("GEMM dimension mismatch")
	}
}

// ScalarReferenceMatmul is the independent correctness reference (i,j,k order).
func ScalarReferenceMatmul(c, a, b []float32, m, n, k int, alpha, beta float32) {
	checkDims(m, n, k, c, a, b)
	if m == 0 || n == 0 {
		return
	}
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			var s float32
			for kk := 0; kk < k; kk++ {
				s += a[i*k+kk] * b[kk*n+j]
			}
			c[i*n+j] = alpha*s + beta*c[i*n+j]
		}
	}
}

// Matmul is cache-blocked pure Go (i-k-j inner over contiguous rows of B and C).
// Alpha is folded once per (i,k); beta applied once. No unsafe, no allocs.
func Matmul(c, a, b []float32, m, n, k int, alpha, beta float32) {
	checkDims(m, n, k, c, a, b)
	if m == 0 || n == 0 {
		return
	}
	if matmulSSE(c, a, b, m, n, k, alpha, beta) {
		return
	}
	if beta == 0 {
		clear(c)
	} else if beta != 1 {
		for i := range c {
			c[i] *= beta
		}
	}
	if alpha == 0 || k == 0 {
		return
	}
	const ib, jb, kb = 16, 32, 32 // tuned on Xeon X5650, 128^3; re-tune per arch
	for ii := 0; ii < m; ii += ib {
		iEnd := min(ii+ib, m)
		for kk := 0; kk < k; kk += kb {
			kEnd := min(kk+kb, k)
			for jj := 0; jj < n; jj += jb {
				jEnd := min(jj+jb, n)
				for i := ii; i < iEnd; i++ {
					rowC := c[i*n+jj : i*n+jEnd]
					rowA := a[i*k+kk : i*k+kEnd]
					for kki := range rowA {
						av := alpha * rowA[kki]
						if av == 0 {
							continue
						}
						rowB := b[(kk+kki)*n+jj : (kk+kki)*n+jEnd]
						for j := range rowB {
							rowC[j] += av * rowB[j]
						}
					}
				}
			}
		}
	}
}

func Dot(a, b []float32) float32 {
	if len(a) != len(b) {
		panic("dot length mismatch")
	}
	// 4-way unroll reduces dependency chain; reassociation tolerated by tests.
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+4 <= len(a); i += 4 {
		s0 += a[i] * b[i]
		s1 += a[i+1] * b[i+1]
		s2 += a[i+2] * b[i+2]
		s3 += a[i+3] * b[i+3]
	}
	s := (s0 + s1) + (s2 + s3)
	for ; i < len(a); i++ {
		s += a[i] * b[i]
	}
	return s
}

// MatVec: y[i] = alpha * sum_k A[i,k]*x[k] + beta*y[i]
func MatVec(y, a, x []float32, m, k int, alpha, beta float32) {
	if m < 0 || k < 0 || len(y) != m || len(a) != m*k || len(x) != k {
		panic("matvec dimension mismatch")
	}
	for i := 0; i < m; i++ {
		y[i] = alpha*Dot(a[i*k:(i+1)*k], x) + beta*y[i]
	}
}
