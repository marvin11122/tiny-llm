//go:build !amd64 || !cgo

package model

func matmulSSE(c, a, b []float32, m, n, k int, alpha, beta float32) bool { return false }
