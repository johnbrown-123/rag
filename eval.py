"""Evaluation harness with comprehensive metrics.

Expected behavior:
  - Load reference QnA and candidate answers.jsonl
  - Compute metrics: Recall@K (if you dump retrieval id lists), QA F1/EM, citation correctness,
    adversarial/contrastive accuracy (if flags/ids exist), latency stats (if logs provided).
  - Write a JSON report to results/metrics.json

NOTE: You may redefine or extend this as long as README documents the usage.
"""

import json
import argparse
import statistics
import os
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from collections import Counter
import re


class Evaluator:
    """Comprehensive evaluation metrics for RAG system."""
    
    def __init__(self):
        """Initialize evaluator."""
        pass
    
    def normalize_answer(self, text: str) -> str:
        """Normalize answer text for comparison.
        
        Args:
            text: Answer text
            
        Returns:
            Normalized text
        """
        # Convert to lowercase
        text = text.lower()
        # Remove punctuation
        text = re.sub(r'[^\w\s]', ' ', text)
        # Remove extra whitespace
        text = ' '.join(text.split())
        return text
    
    def compute_token_f1(self, prediction: str, reference: str) -> float:
        """Compute token-level F1 score.
        
        Args:
            prediction: Predicted answer
            reference: Reference answer
            
        Returns:
            F1 score
        """
        pred_tokens = self.normalize_answer(prediction).split()
        ref_tokens = self.normalize_answer(reference).split()
        
        if not pred_tokens and not ref_tokens:
            return 1.0
        if not pred_tokens or not ref_tokens:
            return 0.0
        
        # Count matches
        pred_counter = Counter(pred_tokens)
        ref_counter = Counter(ref_tokens)
        
        # Calculate precision and recall
        matches = sum((pred_counter & ref_counter).values())
        
        precision = matches / len(pred_tokens) if pred_tokens else 0.0
        recall = matches / len(ref_tokens) if ref_tokens else 0.0
        
        # Calculate F1
        if precision + recall == 0:
            return 0.0
        
        f1 = 2 * precision * recall / (precision + recall)
        return f1
    
    def compute_exact_match(self, prediction: str, reference: str) -> bool:
        """Compute exact match.
        
        Args:
            prediction: Predicted answer
            reference: Reference answer
            
        Returns:
            True if exact match
        """
        pred_norm = self.normalize_answer(prediction)
        ref_norm = self.normalize_answer(reference)
        return pred_norm == ref_norm
    
    def compute_qa_metrics(
        self,
        predictions: List[Dict],
        references: List[Dict]
    ) -> Dict[str, float]:
        """Compute QA F1 and exact match metrics.
        
        Args:
            predictions: List of predicted answers
            references: List of reference answers
            
        Returns:
            Dictionary of metrics
        """
        # Match by question_id
        pred_dict = {p['question_id']: p for p in predictions}
        ref_dict = {r['question_id']: r for r in references}
        
        f1_scores = []
        exact_matches = []
        
        for qid in ref_dict:
            if qid not in pred_dict:
                # Missing prediction
                f1_scores.append(0.0)
                exact_matches.append(0.0)
                continue
            
            pred_answer = pred_dict[qid].get('answer', '')
            ref_answer = ref_dict[qid].get('answer', '')
            
            # Compute F1
            f1 = self.compute_token_f1(pred_answer, ref_answer)
            f1_scores.append(f1)
            
            # Compute EM
            em = 1.0 if self.compute_exact_match(pred_answer, ref_answer) else 0.0
            exact_matches.append(em)
        
        return {
            'qa_f1': statistics.mean(f1_scores) if f1_scores else 0.0,
            'exact_match': statistics.mean(exact_matches) if exact_matches else 0.0,
            'num_evaluated': len(f1_scores)
        }
    
    def compute_citation_correctness(
        self,
        predictions: List[Dict],
        references: List[Dict]
    ) -> float:
        """Compute citation correctness.
        
        Args:
            predictions: List of predicted answers with citations
            references: List of reference answers with citations
            
        Returns:
            Citation correctness score
        """
        pred_dict = {p['question_id']: p for p in predictions}
        ref_dict = {r['question_id']: r for r in references}
        
        scores = []
        
        for qid in ref_dict:
            if qid not in pred_dict:
                scores.append(0.0)
                continue
            
            pred_citations = pred_dict[qid].get('citations', [])
            ref_citations = ref_dict[qid].get('citations', [])
            
            if not ref_citations:
                # No ground truth citations, skip
                continue
            
            if not pred_citations:
                scores.append(0.0)
                continue
            
            # Extract file names from citations
            pred_files = set()
            for cit in pred_citations:
                if isinstance(cit, dict) and 'file' in cit:
                    file_name = Path(cit['file']).name
                    pred_files.add(file_name)
            
            ref_files = set()
            for cit in ref_citations:
                if isinstance(cit, str):
                    file_name = Path(cit).name
                    ref_files.add(file_name)
                elif isinstance(cit, dict) and 'file' in cit:
                    file_name = Path(cit['file']).name
                    ref_files.add(file_name)
            
            # Calculate overlap
            if not ref_files:
                continue
            
            overlap = len(pred_files & ref_files)
            score = overlap / len(ref_files)
            scores.append(score)
        
        return statistics.mean(scores) if scores else 0.0
    
    def compute_type_specific_accuracy(
        self,
        predictions: List[Dict],
        references: List[Dict],
        question_type: str
    ) -> float:
        """Compute accuracy for specific question type.
        
        Args:
            predictions: List of predicted answers
            references: List of reference answers
            question_type: Type of questions to evaluate
            
        Returns:
            Accuracy score
        """
        pred_dict = {p['question_id']: p for p in predictions}
        
        correct = 0
        total = 0
        
        for ref in references:
            qid = ref['question_id']
            ref_type = ref.get('type', '')
            
            if ref_type != question_type:
                continue
            
            total += 1
            
            if qid not in pred_dict:
                continue
            
            pred_answer = pred_dict[qid].get('answer', '')
            ref_answer = ref.get('answer', '')
            
            # Check if answers are similar (using F1 threshold)
            f1 = self.compute_token_f1(pred_answer, ref_answer)
            if f1 > 0.5:  # Threshold for "correct"
                correct += 1
        
        return correct / total if total > 0 else 0.0
    
    def aggregate_latency(self, latency_file: Path) -> Dict[str, Any]:
        """Load and summarize latency.json.
        
        Args:
            latency_file: Path to latency.json
            
        Returns:
            Latency summary
        """
        if not latency_file.exists():
            return {
                'p50_latency_ms': None,
                'p95_latency_ms': None,
                'mean_latency_ms': None
            }
        
        with open(latency_file, 'r') as f:
            latency_data = json.load(f)
        
        components = latency_data.get('components', {})
        
        # Get overall statistics
        if components:
            # Sum p50 and p95 across components for end-to-end estimate
            p50_sum = sum(c.get('p50', 0) for c in components.values())
            p95_sum = sum(c.get('p95', 0) for c in components.values())
            mean_sum = sum(c.get('mean', 0) for c in components.values())
            
            return {
                'p50_latency_ms': p50_sum,
                'p95_latency_ms': p95_sum,
                'mean_latency_ms': mean_sum,
                'components': components
            }
        
        return {
            'p50_latency_ms': None,
            'p95_latency_ms': None,
            'mean_latency_ms': None
        }
    
    def evaluate(
        self,
        predictions: List[Dict],
        references: List[Dict],
        latency_file: Optional[Path] = None
    ) -> Dict[str, Any]:
        """Run full evaluation.
        
        Args:
            predictions: Predicted answers
            references: Reference answers
            latency_file: Optional path to latency.json
            
        Returns:
            Complete metrics dictionary
        """
        print("Computing QA metrics...")
        qa_metrics = self.compute_qa_metrics(predictions, references)
        
        print("Computing citation correctness...")
        citation_score = self.compute_citation_correctness(predictions, references)
        
        print("Computing type-specific accuracies...")
        adversarial_acc = self.compute_type_specific_accuracy(
            predictions, references, 'adversarial'
        )
        contrastive_acc = self.compute_type_specific_accuracy(
            predictions, references, 'contrastive'
        )
        numeric_acc = self.compute_type_specific_accuracy(
            predictions, references, 'numeric'
        )
        factoid_acc = self.compute_type_specific_accuracy(
            predictions, references, 'factoid'
        )
        
        # Aggregate latency
        latency_metrics = {}
        if latency_file:
            print("Aggregating latency statistics...")
            latency_metrics = self.aggregate_latency(latency_file)
        
        # Compile all metrics
        metrics = {
            "qa_f1": qa_metrics['qa_f1'],
            "exact_match": qa_metrics['exact_match'],
            "citation_correctness": citation_score,
            "adversarial_accuracy": adversarial_acc,
            "contrastive_accuracy": contrastive_acc,
            "numeric_accuracy": numeric_acc,
            "factoid_accuracy": factoid_acc,
            "num_questions": qa_metrics['num_evaluated'],
            "num_predictions": len(predictions),
            "num_references": len(references),
            **latency_metrics
        }
        
        return metrics


def load_jsonl(file_path: Path) -> List[Dict]:
    """Load JSONL file.
    
    Args:
        file_path: Path to JSONL file
        
    Returns:
        List of dictionaries
    """
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def main():
    """Main evaluation entry point."""
    ap = argparse.ArgumentParser(description="Evaluate RAG system")
    ap.add_argument('--qna', required=True, help='Reference QnA JSON file')
    ap.add_argument('--answers', required=True, help='Predicted answers JSONL file')
    ap.add_argument('--out', required=True, help='Output metrics JSON file')
    ap.add_argument('--latency', help='Optional latency.json file')
    args = ap.parse_args()
    
    print("="*80)
    print("RAG EVALUATION")
    print("="*80)
    print(f"Reference QnA: {args.qna}")
    print(f"Predictions: {args.answers}")
    print(f"Output: {args.out}")
    if args.latency:
        print(f"Latency file: {args.latency}")
    print("="*80 + "\n")
    
    # Load data
    print("Loading reference QnA...")
    references = json.load(open(args.qna, 'r', encoding='utf-8'))
    
    print("Loading predictions...")
    predictions = load_jsonl(Path(args.answers))
    
    print(f"Loaded {len(references)} references and {len(predictions)} predictions\n")
    
    # Evaluate
    evaluator = Evaluator()
    latency_file = Path(args.latency) if args.latency else None
    
    metrics = evaluator.evaluate(predictions, references, latency_file)
    
    # Save metrics
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)
    
    print("\n" + "="*80)
    print("EVALUATION RESULTS")
    print("="*80)
    print(f"QA F1: {metrics['qa_f1']:.4f}")
    print(f"Exact Match: {metrics['exact_match']:.4f}")
    print(f"Citation Correctness: {metrics['citation_correctness']:.4f}")
    print(f"Factoid Accuracy: {metrics['factoid_accuracy']:.4f}")
    print(f"Adversarial Accuracy: {metrics['adversarial_accuracy']:.4f}")
    print(f"Contrastive Accuracy: {metrics['contrastive_accuracy']:.4f}")
    print(f"Numeric Accuracy: {metrics['numeric_accuracy']:.4f}")
    
    if metrics.get('p50_latency_ms'):
        print(f"\nP50 Latency: {metrics['p50_latency_ms']:.2f}ms")
        print(f"P95 Latency: {metrics['p95_latency_ms']:.2f}ms")
        print(f"Mean Latency: {metrics['mean_latency_ms']:.2f}ms")
    
    print("="*80)
    print(f"\nWrote metrics to {args.out}")


if __name__ == "__main__":
    main()
