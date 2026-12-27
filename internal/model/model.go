package model

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"sort"
)

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

type Config struct {
	VocabSize int
	Dim       int
	FFDim     int
	Heads     int
	Blocks    int
	MaxLen    int
}

type Tokenizer struct {
	Words []string
	Index map[string]int
}

func NewTokenizer(corpus string, minCount int) *Tokenizer {
	counts := map[string]int{}
	for _, raw := range splitWords(corpus) {
		tok := trimPunct(raw)
		if tok == "" {
			continue
		}
		counts[tok]++
	}
	words := make([]string, 0, len(counts)+1)
	words = append(words, "<unk>")
	for w, c := range counts {
		if c >= minCount {
			words = append(words, w)
		}
	}
	sort.SliceStable(words[1:], func(i, j int) bool {
		if counts[words[i+1]] != counts[words[j+1]] {
			return counts[words[i+1]] > counts[words[j+1]]
		}
		return words[i+1] < words[j+1]
	})
	index := make(map[string]int, len(words))
	for i, w := range words {
		index[w] = i
	}
	return &Tokenizer{Words: words, Index: index}
}

func splitWords(s string) []string {
	var out []string
	cur := make([]rune, 0, 32)
	flush := func() {
		if len(cur) > 0 {
			out = append(out, string(cur))
			cur = cur[:0]
		}
	}
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') {
			cur = append(cur, r)
			continue
		}
		flush()
	}
	flush()
	return out
}

func trimPunct(s string) string {
	for len(s) > 0 {
		r := []rune(s)[0]
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') {
			break
		}
		s = s[1:]
	}
	for len(s) > 0 {
		r := []rune(s)[len(s)-1]
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') {
			break
		}
		s = s[:len(s)-1]
	}
	return s
}

func (t *Tokenizer) Encode(s string) []int {
	var ids []int
	for _, raw := range splitWords(s) {
		tok := trimPunct(raw)
		if id, ok := t.Index[tok]; ok {
			ids = append(ids, id)
		} else {
			ids = append(ids, 0)
		}
	}
	return ids
}

func (t *Tokenizer) Decode(ids []int) string {
	parts := make([]string, 0, len(ids))
	for _, id := range ids {
		if id >= 0 && id < len(t.Words) && t.Words[id] != "<unk>" {
			parts = append(parts, t.Words[id])
		}
	}
	out := ""
	for i, p := range parts {
		if i > 0 {
			out += " "
		}
		out += p
	}
	return out
}

func (t *Tokenizer) Size() int { return len(t.Words) }

// EncodePrompt kodiert einen Prompt mit dem Tokenizer des Modells.
func (m *Model) EncodePrompt(s string) []int {
	return m.Tok.Encode(s)
}

// Decode wandelt Token-IDs in Text um.
func (m *Model) Decode(ids []int) string {
	return m.Tok.Decode(ids)
}

// ---------------------------------------------------------------------------
// Tensors und primitive Aktionen
// ---------------------------------------------------------------------------

type Tensor struct {
	Shape []int
	Data  []float32
}

func (t *Tensor) size() int { return len(t.Data) }

func newTensor(shape []int, fill func(i int) float32) *Tensor {
	n := 1
	for _, d := range shape {
		n *= d
	}
	data := make([]float32, n)
	for i := range data {
		data[i] = fill(i)
	}
	return &Tensor{Shape: shape, Data: data}
}

func zerosTensor(shape []int) *Tensor { return newTensor(shape, func(int) float32 { return 0 }) }

func randTensor(rng *rand.Rand, shape []int, std float32) *Tensor {
	return newTensor(shape, func(i int) float32 { return float32(rng.NormFloat64()) * std })
}

func identity(dim int) *Tensor {
	data := make([]float32, dim*dim)
	for i := 0; i < dim; i++ {
		data[i*dim+i] = 1
	}
	return &Tensor{Shape: []int{dim, dim}, Data: data}
}

func softmax(z []float32) []float32 {
	maxZ := z[0]
	for _, v := range z[1:] {
		if v > maxZ {
			maxZ = v
		}
	}
	ex := make([]float32, len(z))
	sum := float32(0)
	for i, v := range z {
		ex[i] = float32(math.Exp(float64(v - maxZ)))
		sum += ex[i]
	}
	for i := range ex {
		ex[i] /= sum
	}
	return ex
}

func gelu(x float32) float32 {
	u := 0.7978845608028654 * (float64(x) + 0.044715*float64(x)*float64(x)*float64(x))
	tanhU := math.Tanh(u)
	return x * float32(0.5*(1+tanhU))
}

func geluGrad(x float32) float32 {
	u := 0.7978845608028654 * (float64(x) + 0.044715*float64(x)*float64(x)*float64(x))
	tanhU := math.Tanh(u)
	base := 0.5 * (1 + tanhU)
	du := 0.7978845608028654 * (1 + 3*0.044715*float64(x)*float64(x))
	inner := 0.5 * (1 - tanhU*tanhU) * du
	return float32(base + float64(x)*inner)
}

func rmsNorm(x, w []float32, dim int) []float32 {
	var sum float64
	for i := 0; i < dim; i++ {
		sum += float64(x[i] * x[i])
	}
	rms := float32(math.Sqrt(sum/float64(dim) + 1e-6))
	out := make([]float32, dim)
	for i := 0; i < dim; i++ {
		out[i] = x[i] / rms * w[i]
	}
	return out
}

func rmsNormBackward(dy, x, w []float32, dim int) []float32 {
	dx := make([]float32, dim)
	h := float32(1e-3)
	for i := 0; i < dim; i++ {
		if w[i] == 0 || dy[i] == 0 {
			continue
		}
		c := dy[i] / w[i]
		for j := 0; j < dim; j++ {
			xp := append([]float32(nil), x...)
			xp[j] += h
			xm := append([]float32(nil), x...)
			xm[j] -= h
			col := (rmsNorm(xp, w, dim)[i] - rmsNorm(xm, w, dim)[i]) / (2 * h)
			dx[j] += c * col
		}
	}
	return dx
}

func addInPlace(dst, src []float32, s float32) {
	for i := range dst {
		dst[i] += s * src[i]
	}
}

func addScaled(dst, src []float32, s float32) []float32 {
	out := make([]float32, len(dst))
	for i := range dst {
		out[i] = dst[i] + s*src[i]
	}
	return out
}

func scaleInPlace(v []float32, s float32) {
	for i := range v {
		v[i] *= s
	}
}

func zeroInPlace(v []float32) {
	for i := range v {
		v[i] = 0
	}
}

// ---------------------------------------------------------------------------
// Modell
// ---------------------------------------------------------------------------

type Block struct {
	Ln1W, Ln1B *Tensor
	QKV        *Tensor
	O          *Tensor
	Ln2W, Ln2B *Tensor
	FFW, FFB   *Tensor
	Heads      int
	Dim        int
	FFDim      int
	Scale      float32
	grads      map[string][]float32
}

type BlockState struct {
	XIn     []float32
	Ln1R    []float32
	QKV     []float32
	Q, K, V []float32
	AttnOut []float32
	Weights []float32
	X2      []float32
	Ln2R    []float32
	FFPre   []float32
	FFAct   []float32
	Hid     []float32
	HeadDim int
}

type Model struct {
	Cfg Config
	Tok *Tokenizer

	Embed, Pos, LnFW, LnFB, Unembed, UnembB *Tensor
	Blocks                                  []*Block

	gradEmbed, gradPos      []float32
	gradLnFW, gradLnFB      []float32
	gradUnembed, gradUnembB []float32
	gradBlocks              []map[string][]float32

	adam        map[string]*Adam
	step        int
	B1, B2, Eps float32
}

type Adam struct {
	M, V []float32
}

type paramEntry struct {
	name   string
	tensor *Tensor
	grad   []float32
	m, v   []float32
}

func (m *Model) params() []paramEntry {
	out := make([]paramEntry, 0, 8+len(m.Blocks)*8)
	push := func(name string, t *Tensor, g []float32) {
		if len(g) != t.size() {
			panic(fmt.Sprintf("Param %s: Tensor %d != Gradient %d", name, t.size(), len(g)))
		}
		out = append(out, paramEntry{name, t, g, make([]float32, t.size()), make([]float32, t.size())})
	}
	push("embed", m.Embed, m.gradEmbed)
	push("pos", m.Pos, m.gradPos)
	push("lnf_w", m.LnFW, m.gradLnFW)
	push("lnf_b", m.LnFB, m.gradLnFB)
	push("unembed", m.Unembed, m.gradUnembed)
	push("unembed_b", m.UnembB, m.gradUnembB)
	for i, b := range m.Blocks {
		p := fmt.Sprintf("b%d", i)
		push(p+".ln1w", b.Ln1W, b.grads["dln1"])
		push(p+".ln1b", b.Ln1B, b.grads["dln1b"])
		push(p+".qkv", b.QKV, b.grads["dqkv"])
		push(p+".o", b.O, b.grads["do"])
		push(p+".ln2w", b.Ln2W, b.grads["dln2"])
		push(p+".ln2b", b.Ln2B, b.grads["dln2b"])
		push(p+".ffw", b.FFW, b.grads["dff"])
		push(p+".ffb", b.FFB, b.grads["dffb"])
	}
	return out
}

func New(cfg Config, tok *Tokenizer, seed int64) *Model {
	rng := rand.New(rand.NewSource(seed))
	dim, ff, vocab := cfg.Dim, cfg.FFDim, cfg.VocabSize
	scale := func(n int) float32 { return float32(1.0 / math.Sqrt(float64(n))) }
	m := &Model{
		Cfg: cfg, Tok: tok,
		Embed:   randTensor(rng, []int{vocab, dim}, 0.02),
		Pos:     randTensor(rng, []int{cfg.MaxLen, dim}, 0.02),
		LnFW:    zerosTensor([]int{dim}),
		LnFB:    zerosTensor([]int{dim}),
		Unembed: randTensor(rng, []int{vocab, dim}, scale(dim)),
		UnembB:  zerosTensor([]int{vocab}),
		B1:      0.9, B2: 0.999, Eps: 1e-8,
		gradEmbed:   make([]float32, vocab*dim),
		gradPos:     make([]float32, cfg.MaxLen*dim),
		gradLnFW:    make([]float32, dim),
		gradLnFB:    make([]float32, dim),
		gradUnembed: make([]float32, vocab*dim),
		gradUnembB:  make([]float32, vocab),
		adam:        map[string]*Adam{},
	}
	for i := 0; i < cfg.Blocks; i++ {
		b := &Block{
			Ln1W: zerosTensor([]int{dim}), Ln1B: zerosTensor([]int{dim}),
			QKV:  randTensor(rng, []int{3 * dim, dim}, scale(dim)),
			O:    identity(dim),
			Ln2W: zerosTensor([]int{dim}), Ln2B: zerosTensor([]int{dim}),
			FFW:   randTensor(rng, []int{ff, dim}, scale(dim)),
			FFB:   zerosTensor([]int{ff}),
			Heads: cfg.Heads, Dim: dim, FFDim: ff,
			Scale: float32(1.0 / math.Sqrt(float64(dim))),
			grads: map[string][]float32{
				"dln1":  make([]float32, dim),
				"dln1b": make([]float32, dim),
				"dqkv":  make([]float32, 3*dim*dim),
				"do":    make([]float32, dim*dim),
				"dln2":  make([]float32, dim),
				"dln2b": make([]float32, dim),
				"dff":   make([]float32, ff*dim),
				"dffb":  make([]float32, ff),
			},
		}
		m.Blocks = append(m.Blocks, b)
	}
	for _, p := range m.params() {
		m.adam[p.name] = &Adam{M: p.m, V: p.v}
	}
	return m
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------

type Fwd struct {
	Logits []float32
	T      int
	Cache  []*BlockState
	FinalX []float32
	Loss   float32
}

func (m *Model) forward(tokens []int) *Fwd {
	cfg := m.Cfg
	T := len(tokens)
	dim, heads, ff := cfg.Dim, cfg.Heads, cfg.FFDim
	headDim := dim / heads

	x := make([]float32, T*dim)
	for t := 0; t < T; t++ {
		copy(x[t*dim:(t+1)*dim], m.Embed.Data[tokens[t]*dim:(tokens[t]+1)*dim])
		if t < cfg.MaxLen {
			for d := 0; d < dim; d++ {
				x[t*dim+d] += m.Pos.Data[t*dim+d]
			}
		}
	}

	cache := make([]*BlockState, cfg.Blocks)
	for bi := 0; bi < cfg.Blocks; bi++ {
		b := m.Blocks[bi]
		st := &BlockState{HeadDim: headDim, XIn: append([]float32(nil), x...)}
		st.Ln1R = make([]float32, T*dim)
		for t := 0; t < T; t++ {
			copy(st.Ln1R[t*dim:(t+1)*dim], rmsNorm(x[t*dim:(t+1)*dim], b.Ln1W.Data, dim))
		}
		st.QKV = make([]float32, T*3*dim)
		for t := 0; t < T; t++ {
			for r := 0; r < 3*dim; r++ {
				row := b.QKV.Data[r*dim : (r+1)*dim]
				acc := float32(0)
				for d := 0; d < dim; d++ {
					acc += row[d] * st.Ln1R[t*dim+d]
				}
				st.QKV[t*3*dim+r] = acc
			}
		}
		st.Q = make([]float32, T*dim)
		st.K = make([]float32, T*dim)
		st.V = make([]float32, T*dim)
		for t := 0; t < T; t++ {
			for h := 0; h < heads; h++ {
				base := h * headDim
				for d := 0; d < headDim; d++ {
					st.Q[t*dim+base+d] = st.QKV[t*3*dim+base+d]
					st.K[t*dim+base+d] = st.QKV[t*3*dim+dim+base+d]
					st.V[t*dim+base+d] = st.QKV[t*3*dim+2*dim+base+d]
				}
			}
		}
		st.AttnOut = make([]float32, T*dim)
		st.Weights = make([]float32, T*T*heads)
		for h := 0; h < heads; h++ {
			base := h * headDim
			for t := 0; t < T; t++ {
				scores := make([]float32, t+1)
				for j := 0; j <= t; j++ {
					dot := 0.0
					for d := 0; d < headDim; d++ {
						dot += float64(st.Q[t*dim+base+d] * st.K[j*dim+base+d])
					}
					scores[j] = float32(dot) * b.Scale
				}
				probs := softmax(scores)
				for j := 0; j <= t; j++ {
					st.Weights[(t*heads+h)*T+j] = probs[j]
				}
				for d := 0; d < headDim; d++ {
					acc := float32(0)
					for j := 0; j <= t; j++ {
						acc += probs[j] * st.V[j*dim+base+d]
					}
					st.AttnOut[t*dim+base+d] = acc
				}
			}
		}
		st.X2 = make([]float32, T*dim)
		for t := 0; t < T; t++ {
			for d := 0; d < dim; d++ {
				st.X2[t*dim+d] = x[t*dim+d] + st.AttnOut[t*dim+d]
			}
		}
		st.Ln2R = make([]float32, T*dim)
		for t := 0; t < T; t++ {
			copy(st.Ln2R[t*dim:(t+1)*dim], rmsNorm(st.X2[t*dim:(t+1)*dim], b.Ln2W.Data, dim))
		}
		st.FFPre = make([]float32, T*ff)
		for t := 0; t < T; t++ {
			for o := 0; o < ff; o++ {
				acc := b.FFB.Data[o]
				for i := 0; i < dim; i++ {
					acc += b.FFW.Data[o*dim+i] * st.Ln2R[t*dim+i]
				}
				st.FFPre[t*ff+o] = acc
			}
		}
		st.FFAct = make([]float32, T*ff)
		for i, v := range st.FFPre {
			st.FFAct[i] = gelu(v)
		}
		st.Hid = make([]float32, T*dim)
		for t := 0; t < T; t++ {
			for o := 0; o < dim; o++ {
				acc := float32(0)
				for i := 0; i < ff; i++ {
					acc += b.FFW.Data[i*dim+o] * st.FFAct[t*ff+i]
				}
				st.Hid[t*dim+o] = st.X2[t*dim+o] + acc
			}
		}
		cache[bi] = st
		x = st.Hid
	}

	final := make([]float32, T*dim)
	for t := 0; t < T; t++ {
		copy(final[t*dim:(t+1)*dim], rmsNorm(x[t*dim:(t+1)*dim], m.LnFW.Data, dim))
	}
	logits := make([]float32, T*cfg.VocabSize)
	for t := 0; t < T; t++ {
		for v := 0; v < cfg.VocabSize; v++ {
			acc := m.UnembB.Data[v]
			for d := 0; d < dim; d++ {
				acc += m.Unembed.Data[v*dim+d] * final[t*dim+d]
			}
			logits[t*cfg.VocabSize+v] = acc
		}
	}
	out := &Fwd{Logits: logits, T: T, Cache: cache, FinalX: final}
	loss := float32(0)
	cnt := 0
	for t := 0; t < T-1; t++ {
		probs := softmax(logits[t*cfg.VocabSize : (t+1)*cfg.VocabSize])
		target := tokens[t+1]
		if probs[target] < 1e-12 {
			loss += 30
		} else {
			loss += -float32(math.Log(float64(probs[target])))
		}
		cnt++
	}
	if cnt > 0 {
		out.Loss = loss / float32(cnt)
	}
	return out
}

// ---------------------------------------------------------------------------
// Training / Sampling / IO
// ---------------------------------------------------------------------------

func (m *Model) TrainStep(batch [][]int, lr float64) float64 {
	for _, p := range m.params() {
		zeroInPlace(p.grad)
	}
	total := 0.0
	for _, seq := range batch {
		f := m.forward(seq)
		m.backward(seq, f)
		total += float64(f.Loss)
	}
	scale := 1 / float32(len(batch))
	m.step++
	bc1 := float32(1.0 / (1 - math.Pow(float64(m.B1), float64(m.step))))
	bc2 := float32(1.0 / (1 - math.Pow(float64(m.B2), float64(m.step))))
	lrF := float32(lr)
	for _, p := range m.params() {
		for i := range p.tensor.Data {
			g := p.grad[i] * scale
			p.m[i] = m.B1*p.m[i] + (1-m.B1)*g
			p.v[i] = m.B2*p.v[i] + (1-m.B2)*g*g
			mhat := p.m[i] / bc1
			vhat := p.v[i] / bc2
			p.tensor.Data[i] -= lrF * mhat / (float32(math.Sqrt(float64(vhat))) + m.Eps)
		}
	}
	return total / float64(len(batch))
}

func (m *Model) StepCount() int { return m.step }

func (m *Model) Perplexity(seqs [][]int) float64 {
	total, n := 0.0, 0
	for _, seq := range seqs {
		if len(seq) < 2 {
			continue
		}
		f := m.forward(seq)
		total += float64(f.Loss) * float64(len(seq)-1)
		n += len(seq) - 1
	}
	if n == 0 {
		return 0
	}
	return math.Exp(total / float64(n))
}

func (m *Model) GreedyNext(ctx []int) int {
	if len(ctx) == 0 {
		return 0
	}
	logits := m.ForwardTokens(ctx)
	base := (len(ctx) - 1) * m.Cfg.VocabSize
	best, bestV := logits[base], 0
	for v := 1; v < m.Cfg.VocabSize; v++ {
		if logits[base+v] > best {
			best, bestV = logits[base+v], v
		}
	}
	return bestV
}

func (m *Model) ForwardTokens(tokens []int) []float32 {
	f := m.forward(tokens)
	return f.Logits
}

func (m *Model) Sample(rng *rand.Rand, prompt []int, n int, temperature float64, topK int) []int {
	out := append([]int(nil), prompt...)
	if temperature <= 0 {
		temperature = 1e-9
	}
	invT := float32(1 / temperature)
	for s := 0; s < n; s++ {
		logits := m.ForwardTokens(out)
		base := (len(out) - 1) * m.Cfg.VocabSize
		scores := make([]float32, m.Cfg.VocabSize)
		for v := 0; v < m.Cfg.VocabSize; v++ {
			scores[v] = logits[base+v] * invT
		}
		if topK > 0 && topK < len(scores) {
			idx := make([]int, len(scores))
			for i := range idx {
				idx[i] = i
			}
			sort.Slice(idx, func(a, b int) bool { return scores[idx[a]] > scores[idx[b]] })
			cut := scores[idx[topK]]
			for i := range scores {
				if scores[i] < cut {
					scores[i] = -float32(math.Inf(1))
				}
			}
		}
		probs := softmax(scores)
		r := rng.Float64()
		acc := 0.0
		pick := len(probs) - 1
		for v := range probs {
			acc += float64(probs[v])
			if acc >= r {
				pick = v
				break
			}
		}
		out = append(out, pick)
	}
	return out
}

type Serializable struct {
	Config   Config
	Words    []string
	Params   []Param
	Training struct {
		Step int
		LR   float32
	}
}

type Param struct {
	Name  string
	Shape []int
	Data  []float32
}

func (m *Model) Snapshot() Serializable {
	ser := Serializable{Config: m.Cfg, Words: m.Tok.Words}
	ser.Training.Step = m.step
	ser.Training.LR = 0.01
	add := func(name string, t *Tensor) {
		ser.Params = append(ser.Params, Param{Name: name, Shape: t.Shape, Data: append([]float32(nil), t.Data...)})
	}
	add("embed", m.Embed)
	add("pos", m.Pos)
	add("lnf_w", m.LnFW)
	add("lnf_b", m.LnFB)
	add("unembed", m.Unembed)
	add("unembed_b", m.UnembB)
	for i, b := range m.Blocks {
		p := fmt.Sprintf("b%d", i)
		add(p+".ln1w", b.Ln1W)
		add(p+".ln1b", b.Ln1B)
		add(p+".qkv", b.QKV)
		add(p+".o", b.O)
		add(p+".ln2w", b.Ln2W)
		add(p+".ln2b", b.Ln2B)
		add(p+".ffw", b.FFW)
		add(p+".ffb", b.FFB)
	}
	return ser
}

func (m *Model) Save(path string) error {
	if err := os.MkdirAll(dirOf(path), 0o755); err != nil {
		return err
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	enc := json.NewEncoder(f)
	enc.SetIndent("", "  ")
	return enc.Encode(m.Snapshot())
}

func dirOf(p string) string {
	for i := len(p) - 1; i >= 0; i-- {
		if p[i] == '/' {
			if i == 0 {
				return "/"
			}
			return p[:i]
		}
	}
	return "."
}

func Load(path string) (*Model, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var ser Serializable
	if err := json.Unmarshal(data, &ser); err != nil {
		return nil, err
	}
	tok := &Tokenizer{Words: ser.Words}
	tok.Index = make(map[string]int, len(tok.Words))
	for i, w := range tok.Words {
		tok.Index[w] = i
	}
	m := &Model{Cfg: ser.Config, Tok: tok, B1: 0.9, B2: 0.999, Eps: 1e-8}
	m.adam = make(map[string]*Adam)
	m.step = ser.Training.Step
	params := map[string]*Tensor{}
	for _, p := range ser.Params {
		t := &Tensor{Shape: p.Shape, Data: p.Data}
		params[p.Name] = t
	}
	lookup := func(name string) *Tensor {
		t, ok := params[name]
		if !ok {
			panic("fehlender Parameter: " + name)
		}
		return t
	}
	m.Embed = lookup("embed")
	m.Pos = lookup("pos")
	m.LnFW = lookup("lnf_w")
	m.LnFB = lookup("lnf_b")
	m.Unembed = lookup("unembed")
	m.UnembB = lookup("unembed_b")
	m.gradEmbed = make([]float32, m.Embed.size())
	m.gradPos = make([]float32, m.Pos.size())
	m.gradLnFW = make([]float32, m.LnFW.size())
	m.gradLnFB = make([]float32, m.LnFB.size())
	m.gradUnembed = make([]float32, m.Unembed.size())
	m.gradUnembB = make([]float32, m.UnembB.size())
	for i := 0; i < ser.Config.Blocks; i++ {
		p := fmt.Sprintf("b%d", i)
		b := &Block{
			Ln1W: lookup(p + ".ln1w"), Ln1B: lookup(p + ".ln1b"),
			QKV: lookup(p + ".qkv"), O: lookup(p + ".o"),
			Ln2W: lookup(p + ".ln2w"), Ln2B: lookup(p + ".ln2b"),
			FFW: lookup(p + ".ffw"), FFB: lookup(p + ".ffb"),
			Heads: ser.Config.Heads, Dim: ser.Config.Dim, FFDim: ser.Config.FFDim,
			Scale: float32(1.0 / math.Sqrt(float64(ser.Config.Dim))),
			grads: map[string][]float32{
				"dln1":  make([]float32, ser.Config.Dim),
				"dln1b": make([]float32, ser.Config.Dim),
				"dqkv":  make([]float32, 3*ser.Config.Dim*ser.Config.Dim),
				"do":    make([]float32, ser.Config.Dim*ser.Config.Dim),
				"dln2":  make([]float32, ser.Config.Dim),
				"dln2b": make([]float32, ser.Config.Dim),
				"dff":   make([]float32, ser.Config.FFDim*ser.Config.Dim),
				"dffb":  make([]float32, ser.Config.FFDim),
			},
		}
		m.Blocks = append(m.Blocks, b)
	}
	for _, p := range m.params() {
		m.adam[p.name] = &Adam{M: p.m, V: p.v}
	}
	return m, nil
}
