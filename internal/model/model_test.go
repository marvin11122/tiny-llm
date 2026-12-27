package model

import (
	"math/rand"
	"path/filepath"
	"strings"
	"testing"
)

func tinyConfig(t *testing.T) (Config, *Tokenizer) {
	t.Helper()
	corpus := "die katze sitzt das haus und die maus schläft ruhig hell tief schnell"
	tok := NewTokenizer(corpus, 1)
	cfg := Config{VocabSize: tok.Size(), Dim: 8, FFDim: 16, Heads: 2, Blocks: 1, MaxLen: 16}
	return cfg, tok
}

func TestTokenizerEncodeDecode(t *testing.T) {
	corpus := "die katze sitzt das haus."
	tok := NewTokenizer(corpus, 1)
	if tok.Encode("die katze") == nil {
		t.Fatal("Encode nil")
	}
	got := tok.Encode("die katze")
	if len(got) != 2 || tok.Words[got[0]] != "die" {
		t.Fatalf("Encode: %v", got)
	}
	if tok.Decode(got) != "die katze" {
		t.Fatalf("Decode: %q", tok.Decode(got))
	}
}

func TestModelTrainSaveLoad(t *testing.T) {
	cfg, tok := tinyConfig(t)
	var sb strings.Builder
	sb.WriteString("die katze sitzt das haus und die maus schläft ruhig\n")
	// Sequenzen aus Encodern bauen
	ids := tok.Encode(sb.String())
	var seqs [][]int
	for i := 0; i < len(ids); i += cfg.MaxLen {
		end := i + cfg.MaxLen
		if end > len(ids) {
			end = len(ids)
		}
		seqs = append(seqs, ids[i:end])
	}
	if len(seqs) == 0 {
		t.Fatal("keine Sequenzen")
	}
	m := New(cfg, tok, 42)
	for i := 0; i < 10; i++ {
		m.TrainStep([][]int{seqs[0]}, 0.05)
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "m.json")
	if err := m.Save(path); err != nil {
		t.Fatalf("Save: %v", err)
	}
	m2, err := Load(path)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if m2.StepCount() != m.StepCount() {
		t.Fatalf("StepCount: %d vs %d", m2.StepCount(), m.StepCount())
	}
	// Sample deterministisch
	rng := rand.New(rand.NewSource(7))
	a := m2.Sample(rng, m2.EncodePrompt("die katze"), 5, 0.8, 0)
	rng2 := rand.New(rand.NewSource(7))
	b := m2.Sample(rng2, m2.EncodePrompt("die katze"), 5, 0.8, 0)
	if len(a) != len(b) || a[0] != b[0] {
		t.Fatalf("Sample nicht deterministisch: %v vs %v", a, b)
	}
	if m2.Decode(a) == "" {
		t.Fatal("Decode leer")
	}
}
