# Usage Guide

This guide covers all usage scenarios for the Semantic Clone Detector.

## Basic Usage

### Scanning a Repository

```bash
python run.py /path/to/repository
```

This will:
1. Recursively scan all Python files
2. Extract functions and methods
3. Detect semantic clones with similarity >= 85%
4. Output results to console

### Scanning a Single File

```bash
python run.py /path/to/file.py
```

## Command Line Options

### Required Arguments

| Argument | Description |
|----------|-------------|
| `path` | Path to repository directory or Python file to scan |

### Optional Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--min-similarity FLOAT` | `0.85` | Minimum similarity threshold (0.0-1.0) |
| `--min-lines INT` | `3` | Minimum function lines to consider |
| `--json` | `false` | Output results as JSON |
| `--summary` | `false` | Show only summary, not full clone list |
| `--verbose`, `-v` | `false` | Show detailed similarity metrics |
| `--limit INT` | `none` | Limit number of results displayed |
| `--include-tests` | `false` | Include test files in analysis |
| `--no-filter` | `false` | Disable quick filtering (slower but thorough) |

## Usage Examples

### Adjusting Similarity Threshold

Lower threshold to find more potential clones:
```bash
python run.py ./src --min-similarity 0.70
```

Higher threshold for only near-exact clones:
```bash
python run.py ./src --min-similarity 0.95
```

### Filtering Small Functions

Ignore trivial functions (getters, setters):
```bash
python run.py ./src --min-lines 10
```

### JSON Output for CI/CD

Generate machine-readable output:
```bash
python run.py ./src --json > clone-report.json
```

Parse in scripts:
```python
import json
with open('clone-report.json') as f:
    report = json.load(f)
    if report['summary']['total_pairs'] > 0:
        print(f"Found {report['summary']['total_pairs']} clone pairs!")
```

### Quick Summary

Get a high-level overview without details:
```bash
python run.py ./src --summary
```

### Verbose Output

See all similarity scores:
```bash
python run.py ./src --verbose
```

Output includes:
```
[1] Similarity: 91.50%
    Function 1: DataProcessor.validate (15 lines)
               src/processing/data.py:45-60
    Function 2: RequestHandler.validate (14 lines)
               src/api/handlers.py:120-134
    Reason: Nearly identical control flow structure; Very similar AST composition
    Details:
      - Jaccard:       88.00%
      - Cosine:        94.50%
      - Control Flow:  92.00%
      - Shingle:       89.30%
```

### Limiting Output

Show only top 10 clones:
```bash
python run.py ./src --limit 10
```

### Including Test Files

By default, test files are excluded. To include them:
```bash
python run.py ./project --include-tests
```

### Thorough Analysis

Disable quick filtering for exhaustive comparison:
```bash
python run.py ./src --no-filter
```

Note: This is significantly slower for large codebases.

## Understanding Output

### Console Output Structure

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
    - RequestHandler.validate (14 lines)
      src/api/handlers.py:120-134
    - FormValidator.check (16 lines)
      src/web/forms.py:88-104

======================================================================
DETECTED CLONES (12 pairs)
======================================================================

[1] Similarity: 94.20%
    Function 1: parse_config (22 lines)
               src/config/loader.py:15-37
    Function 2: load_settings (20 lines)
               src/settings/reader.py:8-28
    Reason: Nearly identical control flow structure; Very similar AST composition
```

### Similarity Explanations

The tool provides human-readable explanations:

| Explanation | Meaning |
|-------------|---------|
| "Nearly identical control flow structure" | Same branches, loops, and nesting |
| "Similar control flow patterns" | Similar but not identical structure |
| "Very similar AST composition" | Same types of operations |
| "Same complexity (N)" | Equal cyclomatic complexity |
| "Same parameter count (N)" | Same function arity |
| "Both return values" | Both have return statements |
| "Both are void functions" | Neither returns values |

### JSON Output Schema

```json
{
  "scan_info": {
    "path": "/path/to/project",
    "file_count": 25,
    "function_count": 142,
    "normalized_count": 140,
    "errors": ["Failed to parse: broken.py"],
    "threshold": 0.85,
    "min_lines": 3,
    "elapsed_seconds": 2.45
  },
  "summary": {
    "total_pairs": 12,
    "total_clusters": 3,
    "avg_similarity": 0.892,
    "max_similarity": 0.975
  },
  "clone_pairs": [
    {
      "function1": {
        "name": "parse_config",
        "qualified_name": "parse_config",
        "filepath": "src/config/loader.py",
        "start_line": 15,
        "end_line": 37,
        "line_count": 22,
        "complexity": 5,
        "arity": 2,
        "has_return": true,
        "is_async": false
      },
      "function2": { ... },
      "scores": {
        "combined": 0.942,
        "jaccard": 0.91,
        "cosine": 0.95,
        "control_flow": 0.98,
        "shingle": 0.92
      },
      "explanation": "Nearly identical control flow structure"
    }
  ],
  "clusters": [
    {
      "size": 3,
      "avg_similarity": 0.925,
      "explanation": "Cluster of 3 similar functions",
      "functions": [ ... ]
    }
  ]
}
```

## CI/CD Integration

### GitHub Actions Example

```yaml
name: Clone Detection
on: [push, pull_request]

jobs:
  detect-clones:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      
      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'
      
      - name: Run clone detection
        run: |
          python run.py ./src --json > clone-report.json
          
      - name: Check for clones
        run: |
          python -c "
          import json
          with open('clone-report.json') as f:
              report = json.load(f)
          pairs = report['summary']['total_pairs']
          if pairs > 10:
              print(f'Warning: {pairs} clone pairs detected')
              exit(1)
          "
      
      - name: Upload report
        uses: actions/upload-artifact@v4
        with:
          name: clone-report
          path: clone-report.json
```

### Pre-commit Hook

```bash
#!/bin/bash
# .git/hooks/pre-commit

python run.py ./src --json --min-similarity 0.95 > /tmp/clones.json

CLONES=$(python -c "import json; print(json.load(open('/tmp/clones.json'))['summary']['total_pairs'])")

if [ "$CLONES" -gt 0 ]; then
    echo "ERROR: $CLONES high-similarity clone pairs detected"
    python run.py ./src --min-similarity 0.95 --limit 5
    exit 1
fi
```

## Best Practices

### Choosing Thresholds

| Use Case | Recommended Threshold |
|----------|----------------------|
| Finding near-duplicates | 0.90 - 0.95 |
| General clone detection | 0.85 (default) |
| Finding similar patterns | 0.70 - 0.80 |
| Research/exploration | 0.60 - 0.70 |

### Interpreting Results

1. **High Similarity (> 90%)**: These are likely copy-paste clones. Consider extracting to a shared utility.

2. **Medium Similarity (75-90%)**: These may be legitimate variations or candidates for refactoring to a common abstraction.

3. **Lower Similarity (< 75%)**: These share patterns but may be intentionally different. Review to determine if consolidation makes sense.

### Performance Tips

1. **Start with defaults**: The default threshold and quick filtering work well for most projects

2. **Use `--limit`**: For large codebases, limit initial output and investigate top clones

3. **Exclude tests initially**: Use `--include-tests` only when specifically looking for test code duplication

4. **JSON for large projects**: Use `--json` and post-process programmatically

## Troubleshooting

### "No functions found"

- Check that the path contains `.py` files
- Verify files are not in excluded directories
- Try with `--min-lines 1` to include small functions

### Slow Performance

- The tool is O(n²) in the number of functions
- Use quick filtering (enabled by default)
- Increase `--min-lines` to reduce function count
- Increase `--min-similarity` to reduce pairs

### Missing Clones

- Try lowering `--min-similarity`
- Use `--no-filter` for exhaustive comparison
- Check if functions are above `--min-lines` threshold

### Parse Errors

- Syntax errors are logged and skipped
- Use `--verbose` or `--json` to see error list
- Fix syntax errors in source files
