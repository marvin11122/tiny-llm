package model

// ---------------------------------------------------------------------------
// Backward
// ---------------------------------------------------------------------------

// dFfAct gibt dL/dFFAct fuer (t,o) zurueck: sum_d dX[t,d] * FFW[o,d]
func dFfAct(b *Block, dX []float32, t, o int) float32 {
	dim := b.Dim
	s := float32(0)
	for d := 0; d < dim; d++ {
		s += dX[t*dim+d] * b.FFW.Data[o*dim+d]
	}
	return s
}

func (m *Model) backward(tokens []int, fwd *Fwd) {
	cfg := m.Cfg
	T, dim := fwd.T, cfg.Dim
	ff, heads := cfg.FFDim, cfg.Heads
	headDim := dim / heads
	cache := fwd.Cache

	dlogits := make([]float32, T*cfg.VocabSize)
	nPos := T - 1
	inv := float32(1) / float32(nPos)
	for t := 0; t < nPos; t++ {
		base := t * cfg.VocabSize
		probs := softmax(fwd.Logits[base : base+cfg.VocabSize])
		for v := 0; v < cfg.VocabSize; v++ {
			dlogits[base+v] = probs[v] * inv
		}
		dlogits[base+tokens[t+1]] -= inv
	}

	dFinal := make([]float32, T*dim)
	for t := 0; t < T; t++ {
		for v := 0; v < cfg.VocabSize; v++ {
			g := dlogits[t*cfg.VocabSize+v]
			if g == 0 {
				continue
			}
			addInPlace(m.gradUnembed[v*dim:(v+1)*dim], fwd.FinalX[t*dim:(t+1)*dim], g)
			m.gradUnembB[v] += g
			for d := 0; d < dim; d++ {
				dFinal[t*dim+d] += g * m.Unembed.Data[v*dim+d]
			}
		}
	}
	dLnFinal := rmsNormBackward(dFinal, cache[cfg.Blocks-1].Hid, m.LnFW.Data, dim)
	addInPlace(m.gradLnFW, dLnFinal, 1)

	dX := dFinal
	for bi := cfg.Blocks - 1; bi >= 0; bi-- {
		b := m.Blocks[bi]
		st := cache[bi]
		g := b.grads

		// --- FFN Teil ---
		dX2 := make([]float32, T*dim)
		dFFpre := make([]float32, T*ff)
		for t := 0; t < T; t++ {
			for d := 0; d < dim; d++ {
				sum := dX[t*dim+d]
				for o := 0; o < ff; o++ {
					sum += dFfAct(b, dX, t, o) * b.FFW.Data[o*dim+d]
				}
				dX2[t*dim+d] = sum
			}
		}
		for t := 0; t < T; t++ {
			for o := 0; o < ff; o++ {
				fa := dFfAct(b, dX, t, o)
				dp := fa * geluGrad(st.FFPre[t*ff+o])
				dFFpre[t*ff+o] = dp
				g["dffb"][o] += dp
				for i := 0; i < dim; i++ {
					g["dff"][o*dim+i] += dp * st.Ln2R[t*dim+i]
				}
			}
		}
		dLn2r := make([]float32, T*dim)
		for t := 0; t < T; t++ {
			for d := 0; d < dim; d++ {
				s := float32(0)
				for o := 0; o < ff; o++ {
					s += dFFpre[t*ff+o] * b.FFW.Data[o*dim+d]
				}
				dLn2r[t*dim+d] = s
			}
		}
		dLn2 := make([]float32, T*dim)
		for t := 0; t < T; t++ {
			copy(dLn2[t*dim:(t+1)*dim], rmsNormBackward(dLn2r[t*dim:(t+1)*dim], st.X2[t*dim:(t+1)*dim], b.Ln2W.Data, dim))
		}
		addInPlace(g["dln2"], dLn2, 1)
		addInPlace(g["dln2b"], dLn2r, 1)
		dX = addScaled(dX2, dLn2, 1)

		// --- Attention ---
		dAttnOut := dX
		dV := make([]float32, T*dim)
		dAttnW := make([]float32, T*T*heads)
		for h := 0; h < heads; h++ {
			base := h * headDim
			for t := 0; t < T; t++ {
				for j := 0; j <= t; j++ {
					a := st.Weights[(t*heads+h)*T+j]
					for d := 0; d < headDim; d++ {
						dV[j*dim+base+d] += a * dAttnOut[t*dim+base+d]
					}
					da := float32(0)
					for d := 0; d < headDim; d++ {
						da += dAttnOut[t*dim+base+d] * st.V[j*dim+base+d]
					}
					dAttnW[(t*heads+h)*T+j] = da
				}
			}
		}
		dQ := make([]float32, T*dim)
		dK := make([]float32, T*dim)
		for h := 0; h < heads; h++ {
			base := h * headDim
			for t := 0; t < T; t++ {
				for k := 0; k <= t; k++ {
					a := st.Weights[(t*heads+h)*T+k]
					ds := dAttnW[(t*heads+h)*T+k] * a * b.Scale
					for d := 0; d < headDim; d++ {
						dQ[t*dim+base+d] += ds * st.K[k*dim+base+d]
						dK[k*dim+base+d] += ds * st.Q[t*dim+base+d]
					}
				}
			}
		}
		// QKV-Zeilen
		for r := 0; r < 3*dim; r++ {
			rowGrad := g["dqkv"][r*dim : (r+1)*dim]
			for t := 0; t < T; t++ {
				var part float32
				switch {
				case r < dim:
					part = dQ[t*dim+r]
				case r < 2*dim:
					part = dK[t*dim+(r-dim)]
				default:
					part = dV[t*dim+(r-2*dim)]
				}
				for d := 0; d < dim; d++ {
					rowGrad[d] += part * st.Ln1R[t*dim+d]
				}
			}
		}
		// dL/dLn1R
		dLn1r := make([]float32, T*dim)
		for t := 0; t < T; t++ {
			for d := 0; d < dim; d++ {
				s := float32(0)
				for r := 0; r < 3*dim; r++ {
					var part float32
					switch {
					case r < dim:
						part = dQ[t*dim+r]
					case r < 2*dim:
						part = dK[t*dim+(r-dim)]
					default:
						part = dV[t*dim+(r-2*dim)]
					}
					s += part * b.QKV.Data[r*dim+d]
				}
				dLn1r[t*dim+d] = s
			}
		}
		dLn1 := make([]float32, T*dim)
		for t := 0; t < T; t++ {
			copy(dLn1[t*dim:(t+1)*dim], rmsNormBackward(dLn1r[t*dim:(t+1)*dim], st.XIn[t*dim:(t+1)*dim], b.Ln1W.Data, dim))
		}
		addInPlace(g["dln1"], dLn1, 1)
		addInPlace(g["dln1b"], dLn1r, 1)
		dX = addScaled(dLn1r, dLn1, 1)
	}

	for t := 0; t < T; t++ {
		addInPlace(m.gradEmbed[tokens[t]*dim:(tokens[t]+1)*dim], dX[t*dim:(t+1)*dim], 1)
		addInPlace(m.gradPos[t*dim:(t+1)*dim], dX[t*dim:(t+1)*dim], 1)
	}
}

// ---------------------------------------------------------------------------
// Training / Sampling / IO
// ---------------------------------------------------------------------------
