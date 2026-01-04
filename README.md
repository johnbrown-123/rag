# HRS Distributed RAG System

A production-grade, distributed Retrieval-Augmented Generation (RAG) system optimized for **CPU-only** environments. It features hybrid retrieval, quantized inference, and intelligent context packing to meet strict latency constraints (p95 < 2s).

## 🚀 Key Features

### ⚡ CPU-Optimized Architecture
- **8-bit Quantization**: Dynamic INT8 quantization for `FLAN-T5` and `CrossEncoder` models to reduce memory and latency.
- **Distributed FAISS**: 4-shard distributed vector index with parallelized searching.
- **Token Budgeting**: Strict **B=1200** token limit enforcement using a Knapsack-based context packer.

### 🧠 Advanced Reasoning
- **Hybrid Retrieval**: Combines Dense (FAISS) and Sparse (BM25) search with **Reciprocal Rank Fusion (RRF)**.
- **Adaptive Reranking**: Fine-tunes a Cross-Encoder on "weakly labeled" data (using synthetic QnA pairs).
- **Dual-Mode Generation**: Automatically routes queries to:
  - **Extractive Mode**: For precise fact-seeking queries.
  - **Abstractive Mode**: For complex synthesis and reasoning.
- **Numeric Reasoning**: Specialized Pandas-based tool for analyzing CSV data with schema awareness.

### 📊 Provenance & Evaluation
- **Precise Citations**: All answers include `[source_ID]` citations mapping back to specific file chunks.
- **Comprehensive Metrics**: Evaluates QA F1, Exact Match, Citation Correctness, and component-wise latency.

---

## 📂 System Architecture

```text
User Query
    │
    ▼
[Query Router] ───(Numeric?)──► [Pandas Numeric Tool] ──► Answer
    │
    │ (Text Query)
    ▼
[Hybrid Retrieval]
    ├───► [Shard 1] [Shard 2] ... (Dense / FAISS)
    └───► [BM25 Index] (Sparse)
            │
            ▼ (Top-100 per shard)
      [RRF Fusion]
            │
            ▼ (Top-50 fused)
[Cross-Encoder Reranker] ◄─── (Fine-tuned Weights)
            │
            ▼ (Top-20)
[Context Packer] (Knapsack Algo, B=1200 Tokens)
            │
            ▼
[Generator (FLAN-T5)] ───► Answer + Citations