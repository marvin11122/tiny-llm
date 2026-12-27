all: build

build:
	go build -o bin/ ./cmd/...

test:
	go test ./... -v

train: build
	./bin/train -corpus data/corpus.txt -out artifacts/tinyllm.json -epochs 40

sample: train
	./bin/sample -model artifacts/tinyllm.json -prompt "die katze" -tokens 40 -temperature 0.8

clean:
	rm -rf bin artifacts
