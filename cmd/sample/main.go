package main

import (
	"flag"
	"fmt"
	"math/rand"
	"os"

	"tinyllm/internal/model"
)

func main() {
	modelPath := flag.String("model", "artifacts/tinyllm.json", "Modell-JSON")
	prompt := flag.String("prompt", "die katze", "Prompt")
	tokens := flag.Int("tokens", 40, "Anzahl neuer Tokens")
	temperature := flag.Float64("temperature", 0.8, "Temperatur (<=0 = greedy)")
	topk := flag.Int("topk", 0, "Top-k beim Sampling (0 = kein)")
	flag.Parse()

	m, err := model.Load(*modelPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "Fehler:", err)
		os.Exit(1)
	}
	rng := rand.New(rand.NewSource(42))
	ctx := m.EncodePrompt(*prompt)
	out := m.Sample(rng, ctx, *tokens, *temperature, *topk)
	fmt.Println(m.Decode(out))
}
