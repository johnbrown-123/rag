"""Reranker module (fine-tuned cross-encoder or small generator reranker).

Requirements:
  - Accept (query, passage) pairs; return improved relevance scores.
  - Support loading fine-tuned weights if provided.
  - Keep inference CPU-only; consider quantization.

Optional:
  - Train loop using weakly labeled QA pairs with hard negatives.
"""

import torch
import random
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass

# Sentence Transformers imports
from sentence_transformers import CrossEncoder, InputExample
from sentence_transformers.cross_encoder.evaluation import CECorrelationEvaluator
from torch.utils.data import DataLoader
import numpy as np

from .retrieve import Passage
from .utils import load_json, quantize_model_for_cpu


class CrossEncoderReranker:
    """Rerank passages using cross-encoder model."""
    
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-12-v2",
        device: str = "cpu",
        max_length: int = 512
    ):
        """Initialize reranker.
        
        Args:
            model_name: Cross-encoder model name or path
            device: Device to run on ('cpu' or 'cuda')
            max_length: Maximum sequence length
        """
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.model = None
    
    def load_model(self):
        """Load cross-encoder model with CPU optimization."""
        if self.model is None:
            print(f"Loading cross-encoder: {self.model_name}")
            self.model = CrossEncoder(
                self.model_name,
                max_length=self.max_length,
                device=self.device
            )
            
            # Apply dynamic quantization if on CPU
            if self.device == 'cpu':
                print("Quantizing CrossEncoder for CPU inference...")
                # CrossEncoder stores the transformer in self.model.model
                # We assume self.model is the CrossEncoder instance, and it has a .model attribute 
                # which is the AutoModelForSequenceClassification
                try:
                    self.model.model = quantize_model_for_cpu(self.model.model)
                except Exception as e:
                    print(f"Warning: Could not quantize reranker: {e}")

    def predict(self, query: str, passage: str) -> float:
        """Predict relevance score for query-passage pair."""
        if self.model is None:
            self.load_model()
        
        scores = self.model.predict([(query, passage)])
        return float(scores[0])
    
    def predict_batch(self, query_passage_pairs: List[Tuple[str, str]]) -> List[float]:
        """Predict scores for multiple pairs."""
        if self.model is None:
            self.load_model()
        
        # Batch size 32 is generally safe for CPU
        scores = self.model.predict(
            query_passage_pairs, 
            batch_size=32, 
            show_progress_bar=False,
            convert_to_numpy=True
        )
        return [float(s) for s in scores]
    
    def rerank(
        self,
        query: str,
        passages: List[Passage],
        top_k: Optional[int] = None
    ) -> List[Passage]:
        """Rerank passages for query.
        
        Args:
            query: Query text
            passages: List of passages to rerank
            top_k: Return top-k results (None = return all)
            
        Returns:
            Reranked passages with updated scores
        """
        if not passages:
            return []
        
        # Create query-passage pairs
        pairs = [(query, p.text) for p in passages]
        
        # Get scores
        scores = self.predict_batch(pairs)
        
        # Update passage scores
        for passage, score in zip(passages, scores):
            passage.score = score
        
        # Sort by score
        reranked = sorted(passages, key=lambda x: x.score, reverse=True)
        
        if top_k is not None:
            reranked = reranked[:top_k]
        
        return reranked


class RerankerTrainer:
    """Fine-tune cross-encoder on weakly labeled data."""
    
    def __init__(
        self,
        base_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        output_dir: str = "results/reranker",
        device: str = "cpu"
    ):
        """Initialize trainer.
        
        Args:
            base_model: Base cross-encoder model
            output_dir: Output directory for trained model
            device: Device to train on
        """
        self.base_model = base_model
        self.output_dir = Path(output_dir)
        self.device = device
        self.model = None
    
    def load_model(self):
        """Load base model for training."""
        if self.model is None:
            print(f"Loading base model for training: {self.base_model}")
            self.model = CrossEncoder(self.base_model, num_labels=1, device=self.device)
    
    def prepare_training_data(
        self,
        qna_file: Path,
        retrieval_results: Optional[Dict[str, List[Passage]]] = None
    ) -> List[InputExample]:
        """Prepare training data (InputExamples) from QnA file.
        
        Implements weak supervision:
        - Positive: (Query, Correct Answer)
        - Negative: (Query, Random Answer from other question)
        - Hard Negative (if available): (Query, High-scoring incorrect passage)
        """
        qna_data = load_json(qna_file)
        examples = []
        
        # Collect all answers to sample negatives from
        all_answers = [item['answer'] for item in qna_data if item.get('answer')]
        
        for item in qna_data:
            query = item['question']
            answer = item['answer']
            qid = item.get('question_id')
            
            if not query or not answer:
                continue

            # 1. Positive Example
            # Score 1.0 indicates relevant
            examples.append(InputExample(texts=[query, answer], label=1.0))
            
            # 2. Hard Negatives (from retrieval results if available)
            if retrieval_results and qid in retrieval_results:
                passages = retrieval_results[qid]
                # Assume top 1 might be positive if it matches, but let's take lower ranks (5-10)
                # as likely hard negatives (relevant keywords but potentially wrong context)
                for neg_passage in passages[5:8]: 
                    examples.append(InputExample(texts=[query, neg_passage.text], label=0.0))
            
            # 3. Weak Negatives (Random Sampling)
            # Essential for training without initial retrieval
            # Pick 2 random answers from other questions
            if len(all_answers) > 5:
                random_negatives = random.sample(all_answers, 2)
                for neg_ans in random_negatives:
                    if neg_ans != answer:
                        examples.append(InputExample(texts=[query, neg_ans], label=0.0))
        
        return examples
    
    def train(
        self,
        train_examples: List[InputExample],
        epochs: int = 3,
        batch_size: int = 16,
        warmup_steps: int = 100
    ):
        """Train cross-encoder using standard SentenceTransformer loop."""
        if self.model is None:
            self.load_model()
        
        if not train_examples:
            print("No training samples available!")
            return
        
        print(f"Training with {len(train_examples)} samples...")
        
        # Create DataLoader
        train_dataloader = DataLoader(
            train_examples, 
            shuffle=True, 
            batch_size=batch_size
        )
        
        # Train
        self.model.fit(
            train_dataloader=train_dataloader,
            epochs=epochs,
            warmup_steps=warmup_steps,
            output_path=str(self.output_dir),
            show_progress_bar=True,
            use_amp=False # Disable mixed precision for CPU safety
        )
        
        print(f"Model saved to {self.output_dir}")


def main():
    """Train or test reranker."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Train or test cross-encoder reranker")
    parser.add_argument('--mode', choices=['train', 'test'], default='test',
                       help='Mode: train or test')
    parser.add_argument('--model', default='cross-encoder/ms-marco-MiniLM-L-12-v2',
                       help='Model name or path')
    parser.add_argument('--qna', help='QnA file for training')
    parser.add_argument('--output', default='results/reranker',
                       help='Output directory')
    parser.add_argument('--epochs', type=int, default=1,
                       help='Training epochs')
    parser.add_argument('--device', default='cpu',
                       help='Device (cpu or cuda)')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        if not args.qna:
            print("Error: --qna required for training")
            return
        
        print("Training reranker...")
        trainer = RerankerTrainer(
            base_model=args.model,
            output_dir=args.output,
            device=args.device
        )
        
        # Prepare data (weak supervision)
        examples = trainer.prepare_training_data(Path(args.qna))
        print(f"Prepared {len(examples)} training examples (Weak Supervision)")
        
        trainer.train(train_examples=examples, epochs=args.epochs)
        
    else:  # test mode
        print("Testing reranker...")
        # Use a small model for testing if not specified
        reranker = CrossEncoderReranker(model_name=args.model, device=args.device)
        
        # Test query
        query = "What is machine learning?"
        passages_text = [
            "Machine learning is a subset of artificial intelligence.",
            "The weather today is sunny and warm.",
            "Machine learning algorithms can learn from data."
        ]
        
        # Create dummy passages
        passages = [
            Passage(
                chunk_id=i,
                text=text,
                score=0.0,
                file="test.txt"
            )
            for i, text in enumerate(passages_text)
        ]
        
        reranked = reranker.rerank(query, passages)
        
        print(f"\nQuery: {query}\n")
        print("Reranked passages:")
        for i, p in enumerate(reranked):
            print(f"{i+1}. Score: {p.score:.4f} | {p.text}")


if __name__ == "__main__":
    main()