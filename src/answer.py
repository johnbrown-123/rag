"""Answer generation with extractive/abstractive routing.

Expected:
  - decide_mode(query) -> {'extractive'|'abstractive'}
  - generate_answer(query, packed_context) -> text + citations

Use a small open-source model (e.g., T5-small) or deterministic extractive baseline.
"""

import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from .pack import PackedContext
from .retrieve import Passage
from .tool_numeric import Citation
from .utils import quantize_model_for_cpu


@dataclass
class Answer:
    """Answer with citations."""
    text: str
    citations: List[Citation]
    mode: str  # 'extractive' or 'abstractive'
    confidence: float = 0.0
    reasoning: str = ""
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'text': self.text,
            'citations': [c.to_dict() for c in self.citations],
            'mode': self.mode,
            'confidence': self.confidence,
            'reasoning': self.reasoning
        }


class AnswerRouter:
    """Decide extractive vs abstractive answering."""
    
    # Question types that typically require extractive answers
    EXTRACTIVE_KEYWORDS = [
        'who', 'when', 'where', 'which', 'what is', 'what was',
        'name', 'identify', 'list', 'define', 'date'
    ]
    
    # Question types that typically require abstractive answers
    ABSTRACTIVE_KEYWORDS = [
        'why', 'how', 'explain', 'describe', 'compare', 'analyze',
        'discuss', 'elaborate', 'summarize', 'relationship', 'difference'
    ]
    
    @staticmethod
    def decide_mode(query: str, passages: Optional[List[Passage]] = None) -> str:
        """Decide extractive vs abstractive mode.
        
        Args:
            query: Query text
            passages: Retrieved passages (for confidence assessment)
            
        Returns:
            'extractive' or 'abstractive'
        """
        query_lower = query.lower().strip()
        
        # 1. Check abstractive keywords (Priority)
        for keyword in AnswerRouter.ABSTRACTIVE_KEYWORDS:
            if query_lower.startswith(keyword) or f" {keyword} " in query_lower:
                return 'abstractive'
                
        # 2. Check extractive keywords
        for keyword in AnswerRouter.EXTRACTIVE_KEYWORDS:
            if query_lower.startswith(keyword) or f" {keyword} " in query_lower:
                # If we have high confidence passages, extractive is safe
                if passages and len(passages) > 0 and passages[0].score > 0.85:
                    return 'extractive'
                return 'extractive'
        
        # 3. Heuristic: Query Length
        # Longer queries usually imply complex information needs
        if len(query.split()) > 10:
            return 'abstractive'
            
        # 4. Default
        return 'extractive'


class BaseAnswerer:
    """Base class for answerers handling model loading and quantization."""
    
    def __init__(self, model_name: str, device: str):
        self.model_name = model_name
        self.device = device
        self.model = None
        self.tokenizer = None
        
    def load_model(self):
        """Load and optionally quantize model."""
        if self.model is None:
            print(f"Loading generator model: {self.model_name}...")
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
                
                # CPU Optimization: Dynamic Quantization
                if self.device == 'cpu':
                    print(f"Applying 8-bit quantization to {self.model_name}...")
                    self.model = quantize_model_for_cpu(self.model)
                else:
                    self.model.to(self.device)
                
                self.model.eval()
            except Exception as e:
                print(f"Error loading model {self.model_name}: {e}")
                raise e


class ExtractiveAnswerer(BaseAnswerer):
    """Extract answer span from context using FLAN-T5."""
    
    def extract(self, query: str, context: PackedContext) -> Answer:
        """Generate extractive answer."""
        if self.model is None:
            self.load_model()
            
        # Constrained generation prompt
        prompt = (
            f"Question: {query}\n"
            f"Context: {context.context}\n\n"
            f"Answer the question using only the provided context. "
            f"Be concise."
        )
        
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=1500, truncation=True)
        if self.device != 'cpu':
            inputs = inputs.to(self.device)
            
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=100,
                num_beams=2,       # Low beams for speed
                early_stopping=True,
                temperature=0.3    # Low temp for factual extraction
            )
            
        answer_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        citations = self._map_citations(context)
        
        return Answer(
            text=answer_text,
            citations=citations,
            mode='extractive',
            confidence=0.9
        )
    
    def _map_citations(self, context: PackedContext) -> List[Citation]:
        # Return all context citations as potential sources
        citations = []
        for p in context.passages:
            citations.append(Citation(
                file=p.file,
                start_line=p.start_line,
                end_line=p.end_line,
                snippet=p.text[:100]
            ))
        return citations


class AbstractiveAnswerer(BaseAnswerer):
    """Generate abstractive answer using FLAN-T5."""
    
    def generate(self, query: str, context: PackedContext) -> Answer:
        """Generate abstractive answer."""
        if self.model is None:
            self.load_model()
            
        # Synthesis prompt
        prompt = (
            f"Question: {query}\n"
            f"Context: {context.context}\n\n"
            f"Synthesize a comprehensive answer from the context above. "
            f"Cite specific sources using the [source_ID] format."
        )
        
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=1500, truncation=True)
        if self.device != 'cpu':
            inputs = inputs.to(self.device)
            
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=256,
                num_beams=4,       # Higher beams for better quality
                early_stopping=True,
                no_repeat_ngram_size=3,
                temperature=0.7
            )
            
        answer_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        citations = self._map_citations(context)
        
        return Answer(
            text=answer_text,
            citations=citations,
            mode='abstractive',
            confidence=0.8
        )
    
    def _map_citations(self, context: PackedContext) -> List[Citation]:
        citations = []
        for p in context.passages:
            citations.append(Citation(
                file=p.file,
                start_line=p.start_line,
                end_line=p.end_line,
                snippet=p.text[:100]
            ))
        return citations


class AnswerGenerator:
    """Main answer generation interface with routing."""
    
    def __init__(
        self,
        extractive_model: str = "google/flan-t5-large",
        abstractive_model: str = "google/flan-t5-large", # Kept 'base' for CPU latency safety
        device: str = "cpu"
    ):
        self.router = AnswerRouter()
        self.extractive_answerer = ExtractiveAnswerer(extractive_model, device)
        self.abstractive_answerer = AbstractiveAnswerer(abstractive_model, device)
    
    def generate(
        self,
        query: str,
        context: PackedContext,
        mode: Optional[str] = None
    ) -> Answer:
        """Generate answer with automatic or manual mode selection."""
        if mode is None:
            mode = self.router.decide_mode(query, context.passages)
        
        if mode == 'extractive':
            return self.extractive_answerer.extract(query, context)
        else:
            return self.abstractive_answerer.generate(query, context)