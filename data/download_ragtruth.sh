#!/usr/bin/env bash
# Clone RAGTruth into data/raw (run from the repository root).
# Source: https://github.com/ParticleMedia/RAGTruth  (MIT licence)
set -euo pipefail

mkdir -p data/raw
cd data/raw

if [ -d RAGTruth ]; then
  echo "RAGTruth already present, pulling latest..."
  git -C RAGTruth pull
else
  git clone https://github.com/ParticleMedia/RAGTruth.git
fi

echo "Done. Raw files in data/raw/RAGTruth/dataset/"
