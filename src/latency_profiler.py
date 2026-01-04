"""Optional helper to measure p50/p95 latencies under concurrency.

This module provides utilities for timing and profiling component latencies:
- Context manager for timing blocks
- Per-component latency tracking
- Statistical summaries (p50, p95, mean, etc.)
- Export to JSON for evaluation
"""

import time
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
from contextlib import contextmanager
from collections import defaultdict
import numpy as np

from .utils import ensure_dir


class LatencyProfiler:
    """Track latency stats per component."""
    
    def __init__(self):
        """Initialize profiler."""
        self.timings: Dict[str, List[float]] = defaultdict(list)
        self.metadata: Dict[str, Any] = {}
        self.start_time = time.time()
    
    @contextmanager
    def profile(self, component: str):
        """Context manager for timing a component.
        
        Args:
            component: Component name
            
        Yields:
            None
            
        Example:
            >>> profiler = LatencyProfiler()
            >>> with profiler.profile("retrieval"):
            ...     # retrieval code here
            ...     pass
        """
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = (time.perf_counter() - start) * 1000  # ms
            self.timings[component].append(elapsed)
    
    def record(self, component: str, duration_ms: float):
        """Manually record a timing.
        
        Args:
            component: Component name
            duration_ms: Duration in milliseconds
        """
        self.timings[component].append(duration_ms)
    
    def get_stats(self) -> Dict[str, Dict[str, float]]:
        """Return p50/p95/mean for each component.
        
        Returns:
            Dictionary mapping component names to statistics
        """
        stats = {}
        
        for component, times in self.timings.items():
            if not times:
                continue
            
            times_array = np.array(times)
            
            stats[component] = {
                "count": len(times),
                "mean": float(np.mean(times_array)),
                "median": float(np.median(times_array)),
                "p50": float(np.percentile(times_array, 50)),
                "p95": float(np.percentile(times_array, 95)),
                "p99": float(np.percentile(times_array, 99)),
                "min": float(np.min(times_array)),
                "max": float(np.max(times_array)),
                "std": float(np.std(times_array)),
                "total": float(np.sum(times_array))
            }
        
        return stats
    
    def get_total_time(self) -> float:
        """Get total elapsed time since initialization.
        
        Returns:
            Total time in seconds
        """
        return time.time() - self.start_time
    
    def get_summary(self) -> Dict[str, Any]:
        """Get comprehensive summary.
        
        Returns:
            Summary dictionary
        """
        stats = self.get_stats()
        
        # Calculate total time across all components
        total_component_time = sum(s["total"] for s in stats.values())
        
        # Calculate overhead (time not accounted for by profiled components)
        total_elapsed = self.get_total_time() * 1000  # Convert to ms
        overhead = max(0, total_elapsed - total_component_time)
        
        return {
            "components": stats,
            "summary": {
                "total_elapsed_ms": total_elapsed,
                "total_component_ms": total_component_time,
                "overhead_ms": overhead,
                "num_components": len(stats),
                "total_measurements": sum(s["count"] for s in stats.values())
            },
            "metadata": self.metadata
        }
    
    def save(self, output_path: Path):
        """Save latency stats to JSON.
        
        Args:
            output_path: Output file path
        """
        output_path = Path(output_path)
        ensure_dir(output_path.parent)
        
        summary = self.get_summary()
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)
    
    def load(self, file_path: Path):
        """Load latency stats from JSON.
        
        Args:
            file_path: Input file path
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Reconstruct timings from stats (approximate)
        if "components" in data:
            for component, stats in data["components"].items():
                # We can't fully reconstruct individual timings, but we can store the stats
                self.metadata[f"{component}_stats"] = stats
        
        if "metadata" in data:
            self.metadata.update(data["metadata"])
    
    def print_summary(self):
        """Print summary to console."""
        summary = self.get_summary()
        
        print("\n" + "="*80)
        print("LATENCY PROFILING SUMMARY")
        print("="*80)
        
        print(f"\nTotal Elapsed Time: {summary['summary']['total_elapsed_ms']:.2f}ms")
        print(f"Total Component Time: {summary['summary']['total_component_ms']:.2f}ms")
        print(f"Overhead: {summary['summary']['overhead_ms']:.2f}ms")
        print(f"Number of Components: {summary['summary']['num_components']}")
        print(f"Total Measurements: {summary['summary']['total_measurements']}")
        
        print("\nPer-Component Statistics:")
        print("-" * 80)
        print(f"{'Component':<25} {'Count':>8} {'Mean':>10} {'Median':>10} {'P95':>10} {'P99':>10}")
        print("-" * 80)
        
        # Sort by total time
        sorted_components = sorted(
            summary['components'].items(),
            key=lambda x: x[1]['total'],
            reverse=True
        )
        
        for component, stats in sorted_components:
            print(f"{component:<25} {stats['count']:>8} "
                  f"{stats['mean']:>9.2f}ms {stats['median']:>9.2f}ms "
                  f"{stats['p95']:>9.2f}ms {stats['p99']:>9.2f}ms")
        
        print("="*80 + "\n")
    
    def reset(self):
        """Reset all timings."""
        self.timings.clear()
        self.metadata.clear()
        self.start_time = time.time()
    
    def set_metadata(self, key: str, value: Any):
        """Set metadata field.
        
        Args:
            key: Metadata key
            value: Metadata value
        """
        self.metadata[key] = value
    
    def merge(self, other: 'LatencyProfiler'):
        """Merge another profiler's timings into this one.
        
        Args:
            other: Another LatencyProfiler instance
        """
        for component, times in other.timings.items():
            self.timings[component].extend(times)
        
        self.metadata.update(other.metadata)


class TimingContext:
    """Simple timing context for one-off measurements."""
    
    def __init__(self, name: str = "operation"):
        """Initialize timing context.
        
        Args:
            name: Operation name
        """
        self.name = name
        self.start_time = None
        self.duration_ms = None
    
    def __enter__(self):
        """Start timing."""
        self.start_time = time.perf_counter()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Stop timing."""
        self.duration_ms = (time.perf_counter() - self.start_time) * 1000
        return False
    
    def __str__(self):
        """String representation."""
        if self.duration_ms is not None:
            return f"{self.name}: {self.duration_ms:.2f}ms"
        return f"{self.name}: not completed"


def time_function(func):
    """Decorator to time function execution.
    
    Args:
        func: Function to time
        
    Returns:
        Wrapped function
        
    Example:
        >>> @time_function
        ... def my_function():
        ...     time.sleep(0.1)
        >>> my_function()
        my_function took 100.xx ms
    """
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        duration = (time.perf_counter() - start) * 1000
        print(f"{func.__name__} took {duration:.2f}ms")
        return result
    return wrapper


def main():
    """Test latency profiler."""
    import time as time_module
    
    profiler = LatencyProfiler()
    
    # Simulate some operations
    print("Running profiling test...")
    
    for i in range(10):
        with profiler.profile("retrieval"):
            time_module.sleep(0.01 + i * 0.005)
        
        with profiler.profile("reranking"):
            time_module.sleep(0.02)
        
        with profiler.profile("generation"):
            time_module.sleep(0.03 + i * 0.002)
    
    # Print summary
    profiler.print_summary()
    
    # Save to file
    output_path = Path("results/latency_test.json")
    profiler.save(output_path)
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
