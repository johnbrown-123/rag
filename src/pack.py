"""Context packing under token budget B=1200.

Heuristic:
  - Score = rerank_score * novelty_penalty * diversity_bonus
  - Select subset maximizing total score under token cost.

Output:
  - Packed context string with inline citations [file:start-end].
"""

from pathlib import Path
from typing import List, Dict, Any, Optional, Set
from dataclasses import dataclass, asdict
import numpy as np

from .retrieve import Passage
from .utils import count_tokens


@dataclass
class PackedContext:
    """Output with inline citations."""
    context: str
    passages: List[Passage]
    total_tokens: int
    query_tokens: int
    num_passages: int
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'context': self.context,
            'passages': [p.to_dict() for p in self.passages],
            'total_tokens': self.total_tokens,
            'query_tokens': self.query_tokens,
            'num_passages': self.num_passages
        }
    
    def format_with_citations(self) -> str:
        """Return context with inline [source_N] markers."""
        return self.context


class ContextPacker:
    """Pack passages under token budget B=1200 using knapsack algorithm."""
    
    def __init__(
        self,
        budget: int = 1200,
        tokenizer_model: str = "google/flan-t5-base",
        novelty_weight: float = 0.3,
        diversity_weight: float = 0.2,
        min_score_threshold: float = 0.01
    ):
        """Initialize packer.
        
        Args:
            budget: Total token budget (Query + Context)
            tokenizer_model: Model for token counting
            novelty_weight: Weight for novelty penalty
            diversity_weight: Weight for diversity bonus
            min_score_threshold: Minimum adjusted score to include passage
        """
        self.budget = budget
        self.tokenizer_model = tokenizer_model
        self.novelty_weight = novelty_weight
        self.diversity_weight = diversity_weight
        self.min_score_threshold = min_score_threshold
    
    def pack(
        self,
        passages: List[Passage],
        query: str,
        method: str = 'greedy'
    ) -> PackedContext:
        """Pack passages under token budget.
        
        Args:
            passages: List of passages to pack
            query: Query text
            method: 'greedy' or 'knapsack' (DP)
            
        Returns:
            PackedContext object
        """
        if not passages:
            return PackedContext("", [], 0, 0, 0)
        
        # 1. Calculate Query Tokens
        query_tokens = count_tokens(query, self.tokenizer_model)
        # Reserve buffer for prompt instructions
        prompt_overhead = 50 
        remaining_budget = self.budget - query_tokens - prompt_overhead
        
        if remaining_budget <= 0:
            return PackedContext("", [], query_tokens, query_tokens, 0)
            
        # 2. Select Passages
        if method == 'knapsack' and len(passages) < 20: 
            # DP is expensive for large N, stick to greedy for many passages
            selected = self.knapsack_pack(passages, remaining_budget)
        else:
            selected = self.greedy_pack(passages, remaining_budget)
            
        # 3. Format Context
        # We re-assign source IDs based on final selection order (1..N)
        formatted_parts = []
        current_tokens = 0
        
        for i, p in enumerate(selected, 1):
            citation = f"[source_{i}]"
            # Format: [source_1] Text...
            part = f"{citation} {p.text}"
            formatted_parts.append(part)
        
        full_context = "\n\n".join(formatted_parts)
        total_tokens = query_tokens + count_tokens(full_context, self.tokenizer_model)
        
        return PackedContext(
            context=full_context,
            passages=selected,
            total_tokens=total_tokens,
            query_tokens=query_tokens,
            num_passages=len(selected)
        )

    def greedy_pack(self, passages: List[Passage], budget: int) -> List[Passage]:
        """Greedy selection with novelty and diversity scoring."""
        selected: List[Passage] = []
        current_cost = 0
        
        # Sort by initial score
        sorted_passages = sorted(passages, key=lambda x: x.score, reverse=True)
        
        for passage in sorted_passages:
            # Calculate cost
            cost = count_tokens(passage.text, self.tokenizer_model)
            
            # Check budget
            if current_cost + cost > budget:
                continue
            
            # Calculate dynamic score
            novelty = self.calculate_novelty(passage, selected)
            diversity = self.calculate_diversity(passage, selected)
            
            # Adjusted Score Formula
            adjusted_score = passage.score * novelty * (1.0 + diversity)
            
            if adjusted_score >= self.min_score_threshold:
                selected.append(passage)
                current_cost += cost
                
        return selected

    def knapsack_pack(self, passages: List[Passage], budget: int) -> List[Passage]:
        """0/1 Knapsack Dynamic Programming approach."""
        n = len(passages)
        costs = [count_tokens(p.text, self.tokenizer_model) for p in passages]
        # Use simple score as value since DP with dynamic novelty is too complex
        values = [p.score * 100 for p in passages] # Scale up for integer DP if needed
        
        # DP Table
        # dp[i][w] = max value using first i items with weight limit w
        # For simplicity/speed with large budgets, we might scale costs down (e.g. /10)
        # or stick to greedy. Here is the standard implementation:
        
        # Optimization: budget is large (1200), so O(N*W) is roughly 20 * 1200 = 24,000 ops. Very fast.
        dp = [[0.0 for _ in range(budget + 1)] for _ in range(n + 1)]
        
        for i in range(1, n + 1):
            for w in range(budget + 1):
                if costs[i-1] <= w:
                    dp[i][w] = max(dp[i-1][w], dp[i-1][w-costs[i-1]] + values[i-1])
                else:
                    dp[i][w] = dp[i-1][w]
                    
        # Backtrack
        selected = []
        w = budget
        for i in range(n, 0, -1):
            if dp[i][w] != dp[i-1][w]:
                selected.append(passages[i-1])
                w -= costs[i-1]
                
        return selected[::-1]

    def calculate_novelty(self, passage: Passage, selected: List[Passage]) -> float:
        """Calculate Jaccard novelty (1.0 = new, 0.0 = redundant)."""
        if not selected:
            return 1.0
            
        passage_words = set(passage.text.lower().split())
        if not passage_words:
            return 0.0
            
        max_overlap = 0.0
        for s in selected:
            s_words = set(s.text.lower().split())
            if not s_words: 
                continue
                
            intersection = len(passage_words & s_words)
            union = len(passage_words | s_words)
            if union > 0:
                overlap = intersection / union
                max_overlap = max(max_overlap, overlap)
                
        return 1.0 - (max_overlap * self.novelty_weight)

    def calculate_diversity(self, passage: Passage, selected: List[Passage]) -> float:
        """Calculate diversity bonus (0.0 to 1.0)."""
        if not selected:
            return 1.0
            
        # Check if file source is present
        for s in selected:
            if s.file == passage.file:
                return 0.0
                
        return self.diversity_weight