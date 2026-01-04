"""Numeric/Tabular tool using pandas.

- Detect numeric/tabular questions.
- Load cited CSV(s), perform computations (sum/avg/filter/join).
- Return value + provenance (rows used).

Provide an interface like:
  compute(query, citations) -> {'value': ..., 'rows': [...]}
"""

import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Union, Set, Tuple
from dataclasses import dataclass, asdict
import pandas as pd
import numpy as np

# Avoid circular import if possible, but we need Passage for typing
if 'src.retrieve' in locals():
    from .retrieve import Passage
else:
    # Fallback for standalone testing
    @dataclass
    class Passage:
        chunk_id: int
        text: str
        score: float
        file: str
        start_char: int = 0
        end_char: int = 0
        start_line: int = 0
        end_line: int = 0
        retrieval_method: str = ""

@dataclass
class Citation:
    """Citation metadata."""
    file: str
    start_line: int = 0
    end_line: int = 0
    snippet: str = ""
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class NumericResult:
    """Result with provenance."""
    value: Any
    rows_used: List[int]
    operation: str
    citations: List[Citation]
    dataframe: Optional[pd.DataFrame] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        result = {
            'value': str(self.value) if not isinstance(self.value, (int, float, str)) else self.value,
            'rows_used': self.rows_used,
            'operation': self.operation,
            'citations': [c.to_dict() for c in self.citations]
        }
        if self.dataframe is not None:
            result['dataframe_shape'] = self.dataframe.shape
        return result


class CSVLoader:
    """Load and cache CSV files."""
    
    def __init__(self):
        """Initialize loader."""
        self.cache: Dict[str, pd.DataFrame] = {}
    
    def load(self, file_path: Path) -> pd.DataFrame:
        """Load CSV file."""
        file_path = Path(file_path)
        file_key = str(file_path)
        
        if file_key not in self.cache:
            try:
                # Optimized loading for potentially large CSVs
                df = pd.read_csv(file_path, low_memory=False)
                # Normalize column names for easier matching
                df.columns = [str(c).strip() for c in df.columns]
                self.cache[file_key] = df
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
                return pd.DataFrame()
        
        return self.cache[file_key]


class SchemaIndex:
    """Index of CSV schemas and values for smart matching."""
    
    def __init__(self):
        self.columns_map: Dict[str, List[str]] = {}  # col_name_lower -> [file_paths]
        self.values_map: Dict[str, List[Tuple[str, str]]] = {}  # value_lower -> [(file, col)]
        self.files: List[Path] = []

    def build(self, files: List[Path], loader: CSVLoader):
        """Build index from files."""
        self.files = files
        for file_path in files:
            df = loader.load(file_path)
            if df.empty:
                continue
            
            str_path = str(file_path)
            
            # Index columns
            for col in df.columns:
                col_lower = col.lower()
                if col_lower not in self.columns_map:
                    self.columns_map[col_lower] = []
                self.columns_map[col_lower].append(str_path)
                
                # Index categorical values (limit to string columns with reasonable cardinality)
                if df[col].dtype == 'object' and df[col].nunique() < 100:
                    for val in df[col].dropna().unique():
                        val_str = str(val).lower()
                        if val_str not in self.values_map:
                            self.values_map[val_str] = []
                        self.values_map[val_str].append((str_path, col))


class NumericComputer:
    """Execute numeric operations on CSV data using schema-aware logic."""
    
    # Operation mapping
    OPERATIONS = {
        'sum': ['sum', 'total', 'add', 'combined'],
        'mean': ['average', 'mean', 'avg'],
        'max': ['maximum', 'max', 'highest', 'largest', 'most'],
        'min': ['minimum', 'min', 'lowest', 'smallest', 'least'],
        'count': ['count', 'how many', 'number of'],
        'median': ['median']
    }
    
    def __init__(self, corpus_dir: Optional[str] = None):
        """Initialize computer."""
        self.corpus_dir = Path(corpus_dir) if corpus_dir else None
        self.csv_loader = CSVLoader()
        self.schema_index = SchemaIndex()
        self._initialized = False
    
    def _ensure_initialized(self):
        """Lazy load schema index."""
        if not self._initialized and self.corpus_dir:
            csv_files = list(self.corpus_dir.glob("*.csv"))
            self.schema_index.build(csv_files, self.csv_loader)
            self._initialized = True
            
    def is_numeric(self, query: str) -> bool:
        """Check if query requires numeric computation.
        
        Uses a robust 3-step check:
        1. Contains numeric keyword (sum, avg, etc.)
        2. OR Contains a regex pattern for math/currency
        3. AND matches at least one column or value in the schema (Context Aware)
        """
        self._ensure_initialized()
        query_lower = query.lower()
        
        # 1. Keyword check
        has_keyword = False
        for op_keywords in self.OPERATIONS.values():
            if any(kw in query_lower for kw in op_keywords):
                has_keyword = True
                break
        
        # 2. Regex check
        has_regex = bool(re.search(r'\d+|\$|€|£', query))
        
        if not (has_keyword or has_regex):
            return False
            
        # 3. Schema Context Check (if index exists)
        # If we have CSVs, we should only say "yes" if the query references known data
        if self.schema_index.files:
            tokens = set(query_lower.split())
            
            # Check for column match
            for col in self.schema_index.columns_map:
                # Check for partial match of multi-word columns
                col_tokens = set(col.split())
                if col in query_lower or not col_tokens.isdisjoint(tokens):
                    return True
            
            # Check for value match (filters)
            for val in self.schema_index.values_map:
                 if f" {val} " in f" {query_lower} " or val == query_lower:
                     return True
            
            # If no schema match, it might be a general math question, 
            # but for this system we strictly want CSV reasoning.
            # We'll return False to let the LLM handle generic "what is 2+2"
            return False
            
        return True

    def compute(
        self,
        query: str,
        cited_files: Optional[List[Path]] = None,
        passages: Optional[List[Passage]] = None
    ) -> NumericResult:
        """Compute answer for numeric query."""
        self._ensure_initialized()
        
        # Determine relevant file
        target_file = None
        if cited_files:
            target_file = str(cited_files[0])
        elif self.schema_index.files:
            # Score files based on query overlap with their columns
            target_file = self._rank_files(query)
        
        if not target_file:
             return NumericResult("No relevant CSV found", [], "none", [])

        df = self.csv_loader.load(Path(target_file))
        if df.empty:
             return NumericResult("Empty or invalid CSV", [], "error", [])

        # Parse Logic
        op_type = self._extract_operation(query)
        target_col = self._identify_target_column(query, df)
        filters = self._extract_filters(query, df)
        
        # Execute
        try:
            result_val, rows, op_desc = self._execute(df, op_type, target_col, filters)
            
            citations = [Citation(
                file=target_file,
                start_line=0,
                end_line=len(df),
                snippet=f"CSV Table: {Path(target_file).name}, Used {len(rows)} rows"
            )]
            
            return NumericResult(result_val, rows, op_desc, citations, dataframe=df)
            
        except Exception as e:
            return NumericResult(f"Error: {str(e)}", [], "error", [])

    def _rank_files(self, query: str) -> Optional[str]:
        """Find the CSV file whose schema best matches the query."""
        query_lower = query.lower()
        file_scores = {}
        
        for file_path in self.schema_index.files:
            str_path = str(file_path)
            score = 0
            df = self.csv_loader.load(file_path)
            
            for col in df.columns:
                if col.lower() in query_lower:
                    score += 2
                elif any(word in query_lower for word in col.lower().split()):
                    score += 0.5
            
            file_scores[str_path] = score
            
        if not file_scores:
            return None
        return max(file_scores.items(), key=lambda x: x[1])[0]

    def _extract_operation(self, query: str) -> str:
        query_lower = query.lower()
        for op, keywords in self.OPERATIONS.items():
            if any(kw in query_lower for kw in keywords):
                return op
        return 'count' # Default

    def _identify_target_column(self, query: str, df: pd.DataFrame) -> Optional[str]:
        """Find the most likely numeric column for the operation."""
        query_lower = query.lower()
        
        # Priority 1: Exact or substring match in query
        best_col = None
        max_len = 0
        
        for col in df.columns:
            col_lower = col.lower()
            if col_lower in query_lower:
                if len(col_lower) > max_len:
                    max_len = len(col_lower)
                    best_col = col
        
        if best_col:
            return best_col
            
        # Priority 2: Common financial/numeric terms
        numeric_keywords = ['revenue', 'sales', 'price', 'cost', 'salary', 'amount', 'value']
        for kw in numeric_keywords:
            if kw in query_lower:
                # Find column matching this keyword
                for col in df.columns:
                    if kw in col.lower():
                        return col
        
        # Priority 3: Fallback to the last numeric column (often the target in simple CSVs)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            return numeric_cols[-1]
            
        return None

    def _extract_filters(self, query: str, df: pd.DataFrame) -> Dict[str, str]:
        """Extract 'Column == Value' filters from query."""
        query_lower = query.lower()
        filters = {}
        
        # Check string columns for value matches
        for col in df.select_dtypes(include=['object']):
            # Optimization: Check unique values if cardinality is low
            if df[col].nunique() < 100:
                for val in df[col].dropna().unique():
                    val_str = str(val).lower()
                    # Boundary check to avoid matching "in" inside "finance"
                    pattern = r'\b' + re.escape(val_str) + r'\b'
                    if re.search(pattern, query_lower):
                        filters[col] = val
                        break # Assume one filter per column for now
        
        # Simple Year extraction
        year_match = re.search(r'\b(19|20)\d{2}\b', query)
        if year_match:
            year = year_match.group()
            # Find a column that looks like a date or year
            for col in df.columns:
                if 'date' in col.lower() or 'year' in col.lower():
                    filters[col] = year
                    break

        return filters

    def _execute(self, df: pd.DataFrame, op: str, col: Optional[str], filters: Dict[str, str]) -> Tuple[Any, List[int], str]:
        """Execute the parsed plan."""
        filtered_df = df.copy()
        filter_descs = []
        
        # Apply filters
        for f_col, f_val in filters.items():
            # Handle date/year filtering loosely
            if 'date' in f_col.lower() and str(f_val).isdigit():
                mask = filtered_df[f_col].astype(str).str.contains(str(f_val), case=False)
            else:
                mask = filtered_df[f_col].astype(str).str.lower() == str(f_val).lower()
            
            if mask.any():
                filtered_df = filtered_df[mask]
                filter_descs.append(f"{f_col}='{f_val}'")
        
        rows_used = filtered_df.index.tolist()
        
        # Clean column data
        if col and col in filtered_df.columns:
            # Try converting to numeric, coercing errors
            if filtered_df[col].dtype == 'object':
                 series = filtered_df[col].astype(str).str.replace(r'[$,€£]', '', regex=True)
                 series = pd.to_numeric(series, errors='coerce')
            else:
                 series = filtered_df[col]
        else:
            series = pd.Series([])

        # Perform Operation
        val = 0
        desc = f"{op.upper()}"
        
        if op == 'count':
            val = len(filtered_df)
            desc = "COUNT(*)"
        elif series.empty:
            val = 0
            desc = "No Data"
        elif op == 'sum':
            val = series.sum()
            desc = f"SUM({col})"
        elif op == 'mean':
            val = series.mean()
            desc = f"AVG({col})"
        elif op == 'max':
            val = series.max()
            desc = f"MAX({col})"
        elif op == 'min':
            val = series.min()
            desc = f"MIN({col})"
        elif op == 'median':
            val = series.median()
            desc = f"MEDIAN({col})"
            
        # Formatting
        if isinstance(val, float):
            val = round(val, 2)
            
        if filter_descs:
            desc += f" WHERE {' AND '.join(filter_descs)}"
            
        return val, rows_used, desc