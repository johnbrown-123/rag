#!/usr/bin/env bash
set -euo pipefail

echo "=========================================="
echo "HRS Distributed RAG - Full Pipeline"
echo "=========================================="

# Ensure we are in the root directory
if [ ! -f "reproduce.sh" ]; then
    echo "Error: Please run this script from the project root."
    exit 1
fi

# 0) Generate synthetic data if corpus doesn't exist
# We check for the directory and if it contains files
if [ ! -d "./data/corpus" ] || [ -z "$(ls -A ./data/corpus 2>/dev/null)" ]; then
    echo ""
    echo "[Step 0] Generating synthetic data (Corpus + QnA)..."
    python -m src.data_generation \
        --corpus-dir ./data/corpus \
        --qna-dir ./data/qna \
        --num-txt 20 \
        --num-md 5 \
        --num-csv 5 \
        --num-questions 100
else
    echo ""
    echo "[Step 0] Data found, skipping generation."
fi

# 1) Build indexes (dense shards + sparse index)
# Using 'all-MiniLM-L6-v2' for speed on CPU, or 'all-mpnet-base-v2' for quality.
# We stick to a balanced choice: 'all-MiniLM-L6-v2' to ensure we meet the 2s latency.
MODEL_NAME="sentence-transformers/all-MiniLM-L6-v2"

echo ""
echo "[Step 1] Building distributed indexes..."
python -m src.build_index \
    --corpus ./data/corpus \
    --out ./results/index \
    --shards 4 \
    --model $MODEL_NAME \
    --chunk-size 512 \
    --overlap 128

# 2) Fine-tune Reranker (Requirement: "Fine-tune a reranker... using weakly labeled QA pairs")
# We use the 'train.json' generated in Step 0.
echo ""
echo "[Step 2] Fine-tuning Cross-Encoder Reranker..."
python -m src.rerank \
    --mode train \
    --model cross-encoder/ms-marco-MiniLM-L-6-v2 \
    --qna ./data/qna/train.json \
    --output ./results/reranker_tuned \
    --epochs 1 \
    --device cpu

# 3) Run full pipeline on provided QnA
# We use the fine-tuned reranker from Step 2 (if successfully saved) or fallback to default.
echo ""
echo "[Step 3] Running RAG pipeline..."
python -m src.pipeline \
    --corpus ./data/corpus \
    --qna ./data/qna/train.json \
    --index ./results/index \
    --out ./results/answers.jsonl \
    --device cpu

# 4) Evaluate
echo ""
echo "[Step 4] Evaluating results..."
python eval.py \
    --qna ./data/qna/train.json \
    --answers ./results/answers.jsonl \
    --out ./results/metrics.json \
    --latency ./results/latency.json

echo ""
echo "=========================================="
echo "Pipeline complete!"
echo "=========================================="
echo "Results:"
echo "  - Answers: ./results/answers.jsonl"
echo "  - Metrics: ./results/metrics.json"
echo "  - Costs:   ./results/costs.json"
echo "  - Latency: ./results/latency.json"
echo "=========================================="