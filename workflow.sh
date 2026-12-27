#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "== vet =="
go vet ./...
echo "== test =="
go test ./... -v
echo "== build =="
go build -o bin/ ./cmd/...
echo "== build.sh (train + sample) =="
./build.sh
echo "WORKFLOW_OK"
