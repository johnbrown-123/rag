"""Token counting and cost tracking for API calls.

This module tracks token usage and costs across all API calls including:
- OpenAI API calls (automatic token extraction)
- Perplexity API calls (manual token counting)
- Local model inference
- Time of call, endpoint, arguments, tokens used, cost, model name
"""

import time
from datetime import datetime
from typing import Dict, Any, List, Optional
from pathlib import Path
from dataclasses import dataclass, asdict
import json

from .utils import count_tokens, calculate_cost, ensure_dir


@dataclass
class APICall:
    """Represents a single API call with token/cost tracking."""
    timestamp: str
    endpoint: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    args: Dict[str, Any]
    duration_ms: float = 0.0
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'APICall':
        """Create from dictionary."""
        return cls(**data)


class TokenTracker:
    """Centralized token and cost tracking for all API calls."""
    
    def __init__(self, output_path: str = "results/costs.json"):
        """Initialize tracker.
        
        Args:
            output_path: Path to save cost tracking data
        """
        self.output_path = Path(output_path)
        self.calls: List[APICall] = []
        self.start_time = time.time()
    
    def track_call(
        self,
        endpoint: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int = 0,
        args: Optional[Dict[str, Any]] = None,
        duration_ms: float = 0.0
    ) -> APICall:
        """Record a single API call with full details.
        
        Args:
            endpoint: API endpoint or operation name
            model: Model name
            prompt_tokens: Number of prompt tokens
            completion_tokens: Number of completion tokens
            args: Additional arguments passed to the API
            duration_ms: Duration in milliseconds
            
        Returns:
            APICall object
        """
        if args is None:
            args = {}
        
        total_tokens = prompt_tokens + completion_tokens
        
        # Calculate cost
        prompt_cost = calculate_cost(prompt_tokens, model, "prompt")
        completion_cost = calculate_cost(completion_tokens, model, "completion")
        total_cost = prompt_cost + completion_cost
        
        call = APICall(
            timestamp=datetime.now().isoformat(),
            endpoint=endpoint,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cost_usd=total_cost,
            args=args,
            duration_ms=duration_ms
        )
        
        self.calls.append(call)
        return call
    
    def track_openai_response(
        self,
        response: Any,
        endpoint: str,
        args: Optional[Dict[str, Any]] = None,
        duration_ms: float = 0.0
    ) -> Optional[APICall]:
        """Auto-extract tokens from OpenAI response.usage.
        
        Args:
            response: OpenAI API response object
            endpoint: API endpoint
            args: API call arguments
            duration_ms: Duration in milliseconds
            
        Returns:
            APICall object or None if usage info not available
        """
        try:
            # Extract from response.usage
            usage = response.usage if hasattr(response, 'usage') else None
            if usage is None:
                return None
            
            model = response.model if hasattr(response, 'model') else "unknown"
            prompt_tokens = usage.prompt_tokens if hasattr(usage, 'prompt_tokens') else 0
            completion_tokens = usage.completion_tokens if hasattr(usage, 'completion_tokens') else 0
            
            return self.track_call(
                endpoint=endpoint,
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                args=args,
                duration_ms=duration_ms
            )
        except Exception as e:
            print(f"Error tracking OpenAI response: {e}")
            return None
    
    def track_perplexity_call(
        self,
        prompt: str,
        completion: str,
        model: str,
        endpoint: str = "perplexity",
        args: Optional[Dict[str, Any]] = None,
        duration_ms: float = 0.0
    ) -> APICall:
        """Manual token counting for Perplexity API with tiktoken.
        
        Args:
            prompt: Prompt text
            completion: Completion text
            model: Model name
            endpoint: API endpoint
            args: API call arguments
            duration_ms: Duration in milliseconds
            
        Returns:
            APICall object
        """
        prompt_tokens = count_tokens(prompt, model)
        completion_tokens = count_tokens(completion, model)
        
        return self.track_call(
            endpoint=endpoint,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            args=args,
            duration_ms=duration_ms
        )
    
    def track_embedding_call(
        self,
        texts: List[str],
        model: str = "text-embedding-ada-002",
        endpoint: str = "embeddings",
        args: Optional[Dict[str, Any]] = None,
        duration_ms: float = 0.0
    ) -> APICall:
        """Track embedding API call.
        
        Args:
            texts: List of texts to embed
            model: Embedding model name
            endpoint: API endpoint
            args: API call arguments
            duration_ms: Duration in milliseconds
            
        Returns:
            APICall object
        """
        total_tokens = sum(count_tokens(text, model) for text in texts)
        
        return self.track_call(
            endpoint=endpoint,
            model=model,
            prompt_tokens=total_tokens,
            completion_tokens=0,
            args={**(args or {}), "num_texts": len(texts)},
            duration_ms=duration_ms
        )
    
    def track_local_inference(
        self,
        prompt: str,
        completion: str,
        model: str,
        endpoint: str = "local_inference",
        args: Optional[Dict[str, Any]] = None,
        duration_ms: float = 0.0
    ) -> APICall:
        """Track local model inference (e.g., FLAN-T5).
        
        Args:
            prompt: Prompt text
            completion: Completion text
            model: Model name
            endpoint: Operation name
            args: Additional arguments
            duration_ms: Duration in milliseconds
            
        Returns:
            APICall object
        """
        prompt_tokens = count_tokens(prompt, "gpt-3.5-turbo")
        completion_tokens = count_tokens(completion, "gpt-3.5-turbo")
        
        # Local models are free, but track tokens for analysis
        call = APICall(
            timestamp=datetime.now().isoformat(),
            endpoint=endpoint,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            cost_usd=0.0,  # Local inference is free
            args=args or {},
            duration_ms=duration_ms
        )
        
        self.calls.append(call)
        return call
    
    def get_summary(self) -> Dict[str, Any]:
        """Return aggregated stats: total tokens, total cost, by model.
        
        Returns:
            Summary dictionary
        """
        if not self.calls:
            return {
                "total_calls": 0,
                "total_tokens": 0,
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "total_cost_usd": 0.0,
                "total_duration_ms": 0.0,
                "by_model": {},
                "by_endpoint": {}
            }
        
        total_tokens = sum(call.total_tokens for call in self.calls)
        total_prompt_tokens = sum(call.prompt_tokens for call in self.calls)
        total_completion_tokens = sum(call.completion_tokens for call in self.calls)
        total_cost = sum(call.cost_usd for call in self.calls)
        total_duration = sum(call.duration_ms for call in self.calls)
        
        # Group by model
        by_model: Dict[str, Dict[str, Any]] = {}
        for call in self.calls:
            if call.model not in by_model:
                by_model[call.model] = {
                    "calls": 0,
                    "tokens": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cost_usd": 0.0,
                    "duration_ms": 0.0
                }
            
            by_model[call.model]["calls"] += 1
            by_model[call.model]["tokens"] += call.total_tokens
            by_model[call.model]["prompt_tokens"] += call.prompt_tokens
            by_model[call.model]["completion_tokens"] += call.completion_tokens
            by_model[call.model]["cost_usd"] += call.cost_usd
            by_model[call.model]["duration_ms"] += call.duration_ms
        
        # Group by endpoint
        by_endpoint: Dict[str, Dict[str, Any]] = {}
        for call in self.calls:
            if call.endpoint not in by_endpoint:
                by_endpoint[call.endpoint] = {
                    "calls": 0,
                    "tokens": 0,
                    "cost_usd": 0.0,
                    "duration_ms": 0.0
                }
            
            by_endpoint[call.endpoint]["calls"] += 1
            by_endpoint[call.endpoint]["tokens"] += call.total_tokens
            by_endpoint[call.endpoint]["cost_usd"] += call.cost_usd
            by_endpoint[call.endpoint]["duration_ms"] += call.duration_ms
        
        return {
            "total_calls": len(self.calls),
            "total_tokens": total_tokens,
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_cost_usd": round(total_cost, 4),
            "total_duration_ms": round(total_duration, 2),
            "avg_duration_ms": round(total_duration / len(self.calls), 2) if self.calls else 0,
            "by_model": by_model,
            "by_endpoint": by_endpoint
        }
    
    def save(self, include_calls: bool = True) -> None:
        """Persist to results/costs.json.
        
        Args:
            include_calls: Whether to include full call log (can be large)
        """
        ensure_dir(self.output_path.parent)
        
        data = {
            "summary": self.get_summary(),
            "session_duration_s": round(time.time() - self.start_time, 2)
        }
        
        if include_calls:
            data["calls"] = [call.to_dict() for call in self.calls]
        
        with open(self.output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def load(self, file_path: Optional[Path] = None) -> None:
        """Load tracking data from file.
        
        Args:
            file_path: Path to load from (defaults to output_path)
        """
        if file_path is None:
            file_path = self.output_path
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if "calls" in data:
            self.calls = [APICall.from_dict(call) for call in data["calls"]]
    
    def print_summary(self) -> None:
        """Print summary to console."""
        summary = self.get_summary()
        
        print("\n" + "="*60)
        print("TOKEN & COST TRACKING SUMMARY")
        print("="*60)
        print(f"Total API Calls: {summary['total_calls']}")
        print(f"Total Tokens: {summary['total_tokens']:,}")
        print(f"  - Prompt Tokens: {summary['total_prompt_tokens']:,}")
        print(f"  - Completion Tokens: {summary['total_completion_tokens']:,}")
        print(f"Total Cost: ${summary['total_cost_usd']:.4f}")
        print(f"Total Duration: {summary['total_duration_ms']:.2f}ms")
        print(f"Avg Duration/Call: {summary['avg_duration_ms']:.2f}ms")
        
        print("\nBy Model:")
        for model, stats in summary['by_model'].items():
            print(f"  {model}:")
            print(f"    Calls: {stats['calls']}")
            print(f"    Tokens: {stats['tokens']:,}")
            print(f"    Cost: ${stats['cost_usd']:.4f}")
        
        print("\nBy Endpoint:")
        for endpoint, stats in summary['by_endpoint'].items():
            print(f"  {endpoint}:")
            print(f"    Calls: {stats['calls']}")
            print(f"    Tokens: {stats['tokens']:,}")
            print(f"    Cost: ${stats['cost_usd']:.4f}")
        
        print("="*60 + "\n")
    
    def reset(self) -> None:
        """Reset all tracking data."""
        self.calls = []
        self.start_time = time.time()

