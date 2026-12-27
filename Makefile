all: build
build:
	go build -o bin/ ./cmd/...
test:
	go test ./...
check: vet test race
vet:
	go vet ./...
race:
	go test -race ./internal/model/
ports:
	sh ports/asm/run.sh
	sh ports/lisp/run.sh
	PATH="/home/eeee/.elan/bin:$$PATH" sh ports/lean4/run.sh
train: build
	./bin/train -corpus data/corpus.txt -out artifacts/tinyllm.json -epochs 40
sample: train
	./bin/sample -model artifacts/tinyllm.json -prompt "die katze" -tokens 40 -temperature 0.8
release:
	mkdir -p dist && CGO_ENABLED=1 go build -trimpath -o dist/sse/ ./cmd/... && CGO_ENABLED=0 go build -trimpath -o dist/plain/ ./cmd/... && tar -czf dist/tinyllm-linux-amd64.tar.gz -C dist sse plain
clean:
	rm -rf bin artifacts dist
.PHONY: all build test check vet race ports train sample release clean
