#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "=== 1. Build ==="
go build -o bin/ ./cmd/...

echo "=== 2. Training ==="
go run ./cmd/train -corpus data/corpus.txt -out artifacts/tinyllm.json -epochs 40 -batch 8

echo "=== 3. Sampling (Temperatur 0.8) ==="
go run ./cmd/sample -model artifacts/tinyllm.json -prompt "die katze" -tokens 40 -temperature 0.8

echo "=== 4. Greedy ==="
go run ./cmd/sample -model artifacts/tinyllm.json -prompt "die katze" -tokens 40 -temperature 0.0
