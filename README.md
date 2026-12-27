# tiny-llm

Kleine Transformer-Lernumgebung in Go (stdlib-only). Ein Go-Training-CLI (`cmd/train`) trainiert ein kleines Neural-Netz, speichert die Gewichte als JSON, und ein "llama.cpp-Ersatz"-CLI (`cmd/sample`) lädt das Modell und generiert Text (Greedy oder Sampling mit Temperatur/Top-k).

## Modell

- Architektur: 2 Pre-LN-Transformer-Blöcke, Dim 64, FFN 128, 4 Attention-Köpfe, MaxLen 64, Vokabular aus dem Corpus (Wörter, `<unk>`).
- Backprop durch QKV, Multi-Head-Attention (causal), FFN (GELU), RMSNorm; Adam (Bias Correction) für alle Parameter.
- Gewichte werden als JSON (gguf-ähnliches Format, `params`/`words`/`config`) gespeichert; `model.Load` stellt das Modell wieder her.

## Setup

Go 1.22+ (keine externen Abhängigkeiten).

```bash
go vet ./...
go test ./...
go build -o bin/ ./cmd/...
```

## Verwendung

Training:

```bash
go run ./cmd/train -corpus data/corpus.txt -out artifacts/tinyllm.json -epochs 12 -batch 8
```

Sampling (mit Modell laden, Prompt-Encodierung, Temperatur, Top-k):

```bash
go run ./cmd/sample -model artifacts/tinyllm.json -prompt "die katze" -tokens 40 -temperature 0.8 -topk 0
go run ./cmd/sample -model artifacts/tinyllm.json -prompt "die katze" -tokens 40 -temperature 0.0
go run ./cmd/sample -model artifacts/tinyllm.json -prompt "die katze" -tokens 24 -temperature 0.0 -topk 5
```

Build-Skript:

```bash
./build.sh
```

## Layout

- `internal/model`: Tokenizer, Config, Tensors, Transformer-Forward/Backward, Adam, TrainStep, Perplexity, Sampling, Snapshot/Load.
- `cmd/train`: Training-CLI (Flags: `-corpus`, `-out`, `-epochs`, `-batch`, `-dim`, `-ff`, `-heads`, `-blocks`, `-maxlen`, `-mincount`, `-lr`, `-seed`).
- `cmd/sample`: Sampling-CLI (Flags: `-model`, `-prompt`, `-tokens`, `-temperature`, `-topk`).
- `data/corpus.txt`: Beispielkorpus.
- `Makefile`, `build.sh`.

## Tests

`go test ./...` — Tokenizer, TrainStep/Save/Load-Roundtrip, deterministisches Sampling.

## Bekannte Einschränkungen

- Die Gradienten des komplexen Backwards (Attention/FFN/RMSNorm) sind nicht vollständig gegen Finite-Differenzen validiert (float32-Toleranz); `gelu`/`geluGrad` wurden dagegen gegen zentrale Differenzen verifiziert (siehe `internal/model/primitive_test.go`).
- Das Modell ist klein (Dim 64, 2 Blöcke); die Lernrate ist begrenzt, Perplexity sinkt von ~57 (uniform) auf ~38.

## Ship-Status (v1.0.0)
- CI: Go (vet/test/race, cgo an+aus) + Ports (ASM/Lisp/Lean4) — CI-Snippet in `docs/ci.yml.snippet` (Push der Workflow-Datei braucht `workflow`-Scope)
- GEMM-Engine: `internal/model/engine*.go`, SSE4.2-Microkernel (cgo, runtime-gated) mit Pure-Go-Fallback; Zahlen in `PERFORMANCE.md`
- Ports: `ports/asm` (SSE4.2-ASM), `ports/lisp` (SBCL), `ports/lean4` (bewiesene Sätze) — je `./run.sh`
- Release: `make release` → `dist/tinyllm-linux-amd64.tar.gz`
- Lizenz: MIT (`LICENSE`)
