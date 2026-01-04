"""End-to-end pipeline orchestrator.

Flow:
  1) Numeric Detection & Routing
  2) Hybrid retrieval over distributed indices
  3) Rerank top-k candidates
  4) Context packing under token budget
  5) Answer generation (with citations)
  6) Write answers.jsonl

CLI:
  python -m src.pipeline --corpus ./data/corpus --qna ./data/qna/train.json --index ./results/index --out ./results/answers.jsonl
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Any, Optional
from tqdm import tqdm

from .retrieve import HybridRetriever, Passage
from .rerank import CrossEncoderReranker
from .pack import ContextPacker
from .answer import AnswerGenerator
from .tool_numeric import NumericComputer
from .token_tracker import TokenTracker
from .latency_profiler import LatencyProfiler
from .utils import load_json, save_jsonl, ensure_dir, count_tokens


class RAGPipeline:
    """End-to-end RAG pipeline with token tracking and profiling."""
    
    def __init__(
        self,
        index_dir: str,
        corpus_dir: str,
        output_dir: str = "results",
        device: str = "cpu"
    ):
        self.index_dir = Path(index_dir)
        self.corpus_dir = Path(corpus_dir)
        self.output_dir = Path(output_dir)
        self.device = device
        
        # Initialize components
        print(f"Initializing RAG pipeline on {device}...")
        
        # 1. Retriever
        self.retriever = HybridRetriever(
            index_dir=self.index_dir,
            alpha=0.5,
            use_rrf=True
        )
        tuned_path = Path("results/reranker_tuned")
        if tuned_path.exists() and any(tuned_path.iterdir()):
            print(f"Loading FINE-TUNED reranker from {tuned_path}...")
            reranker_model = str(tuned_path)
        else:
            print("Warning: Fine-tuned model not found. Using BASE model.")
            reranker_model = "cross-encoder/ms-marco-MiniLM-L-12-v2"
        # 2. Reranker
        # Using L-6 instead of L-12 for 2x speedup on CPU while maintaining accuracy
        # self.reranker = CrossEncoderReranker(
        #     model_name="cross-encoder/ms-marco-MiniLM-L-12-v2", 
        #     device=device
        # )
        self.reranker = CrossEncoderReranker(
            model_name=reranker_model,
            device=device
        )
        
        # 3. Packer
        self.packer = ContextPacker(
            budget=1200,
            tokenizer_model="google/flan-t5-base"
        )
        
        # 4. Generator
        self.answerer = AnswerGenerator(
            extractive_model="google/flan-t5-large",
            abstractive_model="google/flan-t5-large", 
            device=device
        )
        
        # 5. Numeric Tool
        self.numeric_tool = NumericComputer(corpus_dir=str(corpus_dir))
        
        # 6. Utilities
        self.token_tracker = TokenTracker(output_path=str(self.output_dir / "costs.json"))
        self.profiler = LatencyProfiler()
        
        print("Pipeline initialized successfully!")
    
    def process_question(self, question: Dict[str, Any]) -> Dict[str, Any]:
        """Process a single question through the pipeline."""
        query = question['question']
        question_id = question.get('question_id', 'unknown')
        
        # A. Numeric Tool Route
        with self.profiler.profile("numeric_check"):
            is_numeric = self.numeric_tool.is_numeric(query)
            
        if is_numeric:
            with self.profiler.profile("numeric_compute"):
                result = self.numeric_tool.compute(query)
                
                # Check if operation was actually successful
                if result.operation != "error" and result.operation != "none":
                    return {
                        "question_id": question_id,
                        "question": query,
                        "answer": str(result.value),
                        "citations": [c.to_dict() for c in result.citations],
                        "mode": "numeric",
                        "confidence": 1.0,
                        "operation": result.operation
                    }
        
        # B. RAG Route
        # 1. Retrieval
        with self.profiler.profile("retrieval"):
            passages = self.retriever.retrieve(query, top_k=50)
            
        if not passages:
            return {
                "question_id": question_id,
                "question": query,
                "answer": "I could not find any relevant information in the documents.",
                "citations": [],
                "mode": "retrieval_failure",
                "confidence": 0.0
            }
            
        # 2. Reranking
        with self.profiler.profile("reranking"):
            # Top 15 for reranking is a good sweet spot for CPU latency
            reranked = self.reranker.rerank(query, passages, top_k=15)
            
        # 3. Packing
        with self.profiler.profile("packing"):
            packed = self.packer.pack(reranked, query)
            
        # 4. Generation
        with self.profiler.profile("generation"):
            answer = self.answerer.generate(query, packed)
            
        # Logging cost (estimated)
        self.token_tracker.track_local_inference(
            prompt=query + " " + packed.context,
            completion=answer.text,
            model=f"flan-t5-{answer.mode}",
            endpoint="generate"
        )

        return {
            "question_id": question_id,
            "question": query,
            "answer": answer.text,
            "citations": [c.to_dict() for c in answer.citations],
            "mode": answer.mode,
            "confidence": answer.confidence,
            "context_tokens": packed.total_tokens
        }
    
    def run(self, qna_file: Path, output_file: Path, limit: Optional[int] = None):
        """Run batch processing."""
        questions = load_json(qna_file)
        if limit:
            questions = questions[:limit]
            
        results = []
        
        print(f"Processing {len(questions)} questions...")
        for q in tqdm(questions):
            try:
                res = self.process_question(q)
                results.append(res)
            except Exception as e:
                print(f"Error processing {q.get('question_id')}: {e}")
                results.append({
                    "question_id": q.get('question_id'),
                    "question": q.get('question', ''),
                    "answer": "System Error",
                    "citations": [],
                    "mode": "error"
                })
                
        # Save Outputs
        ensure_dir(output_file.parent)
        save_jsonl(results, output_file)
        
        # Save Telemetry
        self.token_tracker.save()
        self.profiler.save(self.output_dir / "latency.json")
        self.profiler.print_summary()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--qna', required=True)
    ap.add_argument('--index', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()
    
    pipeline = RAGPipeline(args.index, args.corpus, Path(args.out).parent, args.device)
    pipeline.run(Path(args.qna), Path(args.out), args.limit)

if __name__ == "__main__":
    main()