# Workflow: tiny-llm

Standard-Ablauf für Entwicklung, Tests und End-to-End-Lauf.

## 1. Checks
```bash
go vet ./...
go test ./...
go build -o bin/ ./cmd/...
```

## 2. Komplettes Pipeline (Build, Training, Sampling)
```bash
./build.sh
```
Das Skript baut die Binaries, trainiert 40 Epochen (Perplexity sinkt von ~57 auf ~38),
rendert Sampling mit Temperatur 0.8 und Greedy-Ausgabe.

## 3. Manuelle Schritte
```bash
go run ./cmd/train -corpus data/corpus.txt -out artifacts/tinyllm.json -epochs 40 -batch 8
go run ./cmd/sample -model artifacts/tinyllm.json -prompt "die katze" -tokens 40 -temperature 0.8
go run ./cmd/sample -model artifacts/tinyllm.json -prompt "die katze" -tokens 40 -temperature 0.0
go run ./cmd/sample -model artifacts/tinyllm.json -prompt "die katze" -tokens 24 -temperature 0.0 -topk 5
```

## 4. Tests
```bash
go test ./... -v
```
