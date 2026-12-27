package model

import (
	"math"
	"testing"
)

func TestGeluGradFD(t *testing.T) {
	for _, x := range []float32{-1.5, -0.3, 0, 0.7, 1.2, 2.0} {
		h := float32(1e-3)
		fp := gelu(x + h)
		fm := gelu(x - h)
		fd := (float64(fp) - float64(fm)) / (2 * float64(h))
		ana := float64(geluGrad(x))
		rel := math.Abs(fd-ana) / math.Max(math.Max(math.Abs(fd), math.Abs(ana)), 1e-9)
		if rel > 0.01 {
			t.Errorf("geluGrad(%g): ana=%g fd=%g rel=%g", x, ana, fd, rel)
		}
	}
}
