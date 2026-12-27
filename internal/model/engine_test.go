package model

import (
	"math"
	"math/rand"
	"testing"
)

func close32(a, b float32, tol float64) bool {
	if math.IsNaN(float64(a)) && math.IsNaN(float64(b)) {
		return true
	}
	if math.IsInf(float64(a), 0) || math.IsInf(float64(b), 0) {
		return a == b
	}
	d := math.Abs(float64(a - b))
	s := math.Max(math.Max(math.Abs(float64(a)), math.Abs(float64(b))), 1.0)
	return d/s <= tol
}

func TestGEMMDifferential(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	cases := [][3]int{{0, 0, 0}, {1, 1, 1}, {0, 5, 3}, {5, 0, 3}, {3, 1, 4}, {5, 7, 3}, {4, 8, 4}, {13, 17, 11}, {64, 64, 64}, {3, 3, 0}}
	for _, tc := range cases {
		m, n, k := tc[0], tc[1], tc[2]
		for _, ab := range [][2]float32{{1, 0}, {1, 1}, {0, 1}, {2, -1}, {-0.5, 0.5}} {
			a := make([]float32, m*k)
			b := make([]float32, k*n)
			c0 := make([]float32, m*n)
			for i := range a {
				a[i] = float32(rng.Float64()*2 - 1)
			}
			for i := range b {
				b[i] = float32(rng.Float64()*2 - 1)
			}
			for i := range c0 {
				c0[i] = float32(rng.Float64()*2 - 1)
			}
			c1 := append([]float32(nil), c0...)
			c2 := append([]float32(nil), c0...)
			Matmul(c1, a, b, m, n, k, ab[0], ab[1])
			ScalarReferenceMatmul(c2, a, b, m, n, k, ab[0], ab[1])
			for i := range c1 {
				if !close32(c1[i], c2[i], 1e-4) {
					t.Fatalf("m%d n%d k%d ab%v [%d] %g vs %g", m, n, k, ab, i, c1[i], c2[i])
				}
			}
		}
	}
	// NaN/Inf propagation check (just must not panic, values compared via close32)
	a := []float32{float32(math.NaN()), 1}
	b := []float32{1, 0, 0, 1}
	c := []float32{0, 0}
	Matmul(c, a, b, 1, 2, 2, 1, 0)
	_ = c
}

func TestDotMatVec(t *testing.T) {
	if Dot(nil, nil) != 0 {
		t.Fatal("empty dot")
	}
	if got := Dot([]float32{1, 2, 3}, []float32{4, 5, 6}); got != 32 {
		t.Fatal(got)
	}
	y := []float32{10, 10}
	a := []float32{1, 2, 3, 4}
	x := []float32{1, 1}
	MatVec(y, a, x, 2, 2, 1, 0) // [3,7]
	if y[0] != 3 || y[1] != 7 {
		t.Fatal(y)
	}
}

func benchData(m, n, k int) ([]float32, []float32, []float32) {
	rng := rand.New(rand.NewSource(1))
	a := make([]float32, m*k)
	b := make([]float32, k*n)
	c := make([]float32, m*n)
	for i := range a {
		a[i] = float32(rng.Float64()*2 - 1)
	}
	for i := range b {
		b[i] = float32(rng.Float64()*2 - 1)
	}
	return c, a, b
}
func BenchmarkMatmulBlocked(b *testing.B) {
	c, a, bb := benchData(128, 128, 128)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		Matmul(c, a, bb, 128, 128, 128, 1, 0)
	}
}
func BenchmarkMatmulScalar(b *testing.B) {
	c, a, bb := benchData(128, 128, 128)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		ScalarReferenceMatmul(c, a, bb, 128, 128, 128, 1, 0)
	}
}
