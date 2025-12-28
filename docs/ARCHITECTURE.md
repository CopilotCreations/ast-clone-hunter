# Architecture

This document describes the technical architecture of the Semantic Clone Detector.

## Overview

The Semantic Clone Detector is a pure Python static analysis tool that identifies semantically similar code without using machine learning, embeddings, or external APIs. It operates entirely through deterministic algorithmic analysis of Python Abstract Syntax Trees (ASTs).

## System Design

```
┌─────────────────────────────────────────────────────────────────────┐
│                           CLI Entry Point                            │
│                              (run.py)                                │
└─────────────────────┬───────────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────────────┐
│                              Parser                                  │
│                          (src/parser.py)                            │
│  • File discovery                                                    │
│  • AST parsing                                                       │
│  • Function extraction                                               │
└─────────────────────┬───────────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────────────┐
│                            Normalizer                                │
│                        (src/normalizer.py)                          │
│  • Variable name normalization                                       │
│  • Literal value normalization                                       │
│  • Feature extraction                                                │
└─────────────────────┬───────────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────────────┐
│                            Similarity                                │
│                        (src/similarity.py)                          │
│  • Pairwise comparison                                               │
│  • Quick filtering                                                   │
│  • Clone clustering                                                  │
└─────────────────────┬───────────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────────────┐
│                             Reporter                                 │
│                         (src/reporter.py)                           │
│  • Console formatting                                                │
│  • JSON generation                                                   │
│  • Summary reports                                                   │
└─────────────────────────────────────────────────────────────────────┘
```

## Module Details

### Parser (`src/parser.py`)

The parser module is responsible for:

1. **File Discovery**: Recursively scanning directories for Python files while respecting exclusion patterns (virtualenvs, `__pycache__`, etc.)

2. **AST Parsing**: Converting Python source files into Abstract Syntax Trees with graceful error handling for syntax errors

3. **Function Extraction**: Identifying and extracting both top-level functions and class methods

Key data structure:
```python
@dataclass
class FunctionInfo:
    name: str              # Function name
    filepath: str          # Source file path
    start_line: int        # Starting line number
    end_line: int          # Ending line number
    ast_node: ast.FunctionDef  # The AST node
    class_name: Optional[str]  # Parent class if method
    source_code: str       # Original source code
```

### Normalizer (`src/normalizer.py`)

The normalizer transforms ASTs into a canonical form to enable semantic comparison:

#### Normalization Rules

| Original | Normalized | Rationale |
|----------|------------|-----------|
| Variable names (`x`, `data`, `result`) | `v1`, `v2`, `v3` | Names are arbitrary |
| Parameters (`arg1`, `config`) | `p1`, `p2` | Parameter names don't affect behavior |
| Integer literals (`42`, `100`) | `INT` | Specific values rarely matter |
| String literals (`"hello"`) | `STR` | String content is incidental |
| Float literals (`3.14`) | `FLOAT` | Numeric precision is incidental |
| Boolean literals | `BOOL` | Kept as type marker |
| Attribute access (`obj.method`) | `obj.ATTR` | Attribute names normalized |
| Function names | `FUNC` | Function identity normalized |
| Imports | `MODULE`, `IMPORT` | Import specifics normalized |

#### Preserved Elements

The following structural elements are preserved as they indicate semantic behavior:

- **Control flow**: `if`, `elif`, `else`, `for`, `while`, `try`, `except`
- **Operators**: `+`, `-`, `*`, `/`, `==`, `<`, `>`
- **Boolean operations**: `and`, `or`, `not`
- **Call structure**: Function call arity (number of arguments)
- **Nesting depth**: How deeply nested code blocks are

#### Feature Extraction

For each normalized function, we extract:

1. **Node Frequency Vector**: Count of each AST node type
   ```python
   {'If': 2, 'For': 1, 'BinOp': 5, 'Call': 3, ...}
   ```

2. **Control Flow Signature**: Ordered sequence of control flow nodes with depth
   ```python
   ('FunctionDef@0', 'For@1', 'If@2', 'Return@1')
   ```

3. **Nesting Depth Histogram**: Count of nodes at each depth level
   ```python
   [1, 5, 8, 3, 1]  # nodes at depth 0, 1, 2, 3, 4
   ```

4. **Complexity Score**: Cyclomatic-like complexity metric
   ```python
   complexity = 1 + branches + loops + boolean_ops
   ```

5. **Token Shingles**: Hash values of n-gram sequences from AST traversal
   ```python
   {hash(('If', 'Compare', 'BinOp')), hash(('Compare', 'BinOp', 'Name')), ...}
   ```

### Similarity (`src/similarity.py`)

The similarity module computes similarity scores between normalized functions.

#### Similarity Metrics

1. **Jaccard Similarity** (weight: 0.15)
   - Compares sets of node types present in each function
   - Formula: `|A ∩ B| / |A ∪ B|`
   - Good for detecting functions using similar constructs

2. **Cosine Similarity** (weight: 0.30)
   - Compares frequency vectors of node types
   - Formula: `(A · B) / (|A| × |B|)`
   - Captures similarity in AST composition

3. **Control Flow Similarity** (weight: 0.30)
   - Uses SequenceMatcher on control flow signatures
   - Captures structural similarity in program flow
   - Most important for semantic clone detection

4. **Shingle Similarity** (weight: 0.25)
   - Jaccard similarity over token shingle hashes
   - Provides local structural similarity
   - Robust to minor reorderings

#### Combined Score

```python
combined = (0.15 × jaccard + 0.30 × cosine + 
            0.30 × control_flow + 0.25 × shingle)
```

#### Quick Filtering

To avoid O(n²) complexity with large codebases, we use pruning heuristics:

1. **Complexity Filter**: Skip if complexity difference > 50%
2. **Line Count Filter**: Skip if line count difference > 50%
3. **Control Flow Filter**: Skip if signature overlap < 30%
4. **Shingle Filter**: Skip if shingle overlap < 20%

These cheap checks eliminate obviously dissimilar pairs before expensive computation.

#### Clustering Algorithm

Clone clustering uses a union-find approach:

1. For each pair above threshold, create/merge clusters
2. Track cluster membership for each function
3. Compute average similarity within clusters
4. Sort clusters by size and average similarity

### Reporter (`src/reporter.py`)

The reporter module formats output for humans or machines.

#### Console Output

```
======================================================================
SCAN SUMMARY
======================================================================
  Files scanned:     25
  Functions found:   142

======================================================================
CLONE CLUSTERS (3 groups)
======================================================================
[Cluster 1] 3 functions, avg similarity: 92.50%
    - DataProcessor.validate (15 lines)
      src/processing/data.py:45-60
    ...
```

#### JSON Output

```json
{
  "scan_info": {
    "path": "/project",
    "file_count": 25,
    "function_count": 142
  },
  "summary": {
    "total_pairs": 12,
    "total_clusters": 3,
    "avg_similarity": 0.89
  },
  "clone_pairs": [...],
  "clusters": [...]
}
```

## Performance Considerations

### Time Complexity

- **Parsing**: O(n) where n = total lines of code
- **Normalization**: O(n) where n = total AST nodes
- **Comparison**: O(m²) where m = number of functions (with quick filtering)
- **Clustering**: O(p) where p = number of similar pairs

### Space Complexity

- **AST Storage**: O(n) for all function ASTs
- **Feature Vectors**: O(m × f) where f = feature dimension
- **Results**: O(p) for similar pairs

### Optimizations

1. **Lazy Source Loading**: Source code only loaded when needed
2. **Quick Filtering**: Cheap heuristics prune 60-80% of comparisons
3. **Hash-Based Shingles**: O(1) shingle comparison via hash sets
4. **Streaming File Discovery**: Generator-based to avoid loading all paths

## Dependencies

The tool uses **only Python standard library** for core functionality:

- `ast`: Abstract Syntax Tree manipulation
- `difflib`: Sequence matching
- `math`: Mathematical operations
- `itertools`: Combinatorial iteration
- `collections`: Counter and other data structures
- `dataclasses`: Data class definitions
- `json`: JSON serialization
- `pathlib`: Path handling

Development dependencies (testing/linting) are separate.

## Error Handling

The tool gracefully handles:

- **Syntax Errors**: Files that don't parse are logged and skipped
- **Encoding Issues**: UTF-8 with fallback for other encodings
- **Empty Files**: Processed without error
- **Nested Functions**: Currently extracted from top-level only
- **Dynamically Generated Code**: Skipped if not parseable

## Extensibility

### Adding New Similarity Metrics

1. Implement a function in `similarity.py`:
   ```python
   def my_similarity(func1: NormalizedFunction, func2: NormalizedFunction) -> float:
       ...
   ```

2. Add to `compute_similarity()` with appropriate weight

### Adding New Normalization Rules

1. Add a `visit_*` method in `ASTNormalizer`
2. Update feature extraction if new features needed

### Supporting Other Languages

The architecture is language-agnostic at the similarity level. To add a new language:

1. Create a new parser for that language's AST
2. Map AST nodes to normalized form
3. Reuse existing similarity computations
