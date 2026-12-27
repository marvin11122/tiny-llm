package model

// GEMM: C = alpha*A*B + beta*C, row-major. A MxK, B KxN, C MxN.
func checkDims(m, n, k int, c, a, b []float32) {
	if m < 0 || n < 0 || k < 0 {
		panic("negative dimension")
	}
	// overflow guard
	if int64(m) > 0 && int64(n) > int64(1<<62)/int64(m) {
		panic("dimension overflow")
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

// Matmul is cache/register-blocked pure Go: 4x8 micro-tile, i-k-j inner.
// No unsafe pointer arithmetic; bounds & remainders handled generally.
func Matmul(c, a, b []float32, m, n, k int, alpha, beta float32) {
	checkDims(m, n, k, c, a, b)
	if m == 0 || n == 0 {
		return
	}
	if beta != 1 {
		for i := range c {
			c[i] *= beta
		}
	} else if alpha == 0 {
		return
	}
	if alpha == 0 {
		return // beta already applied
	}
	const rb, cb = 4, 8
	for ii := 0; ii < m; ii += rb {
		iEnd := min(ii+rb, m)
		for jj := 0; jj < n; jj += cb {
			jEnd := min(jj+cb, n)
			// micro-tile accumulators held in local array (register-blocked)
			var acc [4][8]float32
			for kk := 0; kk < k; kk++ {
				for i := ii; i < iEnd; i++ {
					av := alpha * a[i*k+kk]
					rowB := b[kk*n+jj : kk*n+jEnd]
					for j := jj; j < jEnd; j++ {
						acc[i-ii][j-jj] += av * rowB[j-jj]
					}
				}
			}
			for i := ii; i < iEnd; i++ {
				for j := jj; j < jEnd; j++ {
					c[i*n+j] += acc[i-ii][j-jj]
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
