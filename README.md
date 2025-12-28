# Semantic Clone Detector

A powerful static analysis tool for detecting semantically similar (near-duplicate) code across Python repositories using AST-based analysis.

## Features

- **Pure Static Analysis**: No ML models, embeddings, or external APIs required
- **AST-Based Detection**: Deep structural analysis using Python's Abstract Syntax Tree
- **Semantic Normalization**: Ignores variable names, literal values, and formatting differences
- **Multiple Similarity Metrics**: Combines Jaccard, cosine, control-flow, and shingle similarity
- **Clustering**: Groups related clones into clusters for easier review
- **Flexible Output**: Console-friendly and JSON formats

## Installation

```bash
# Clone the repository
git clone https://github.com/your-org/ast-clone-hunter.git
cd ast-clone-hunter

# Install dependencies (development only - core uses standard library)
pip install -r requirements.txt
```

## Quick Start

```bash
# Scan a repository
python run.py /path/to/your/project

# With custom similarity threshold
python run.py /path/to/project --min-similarity 0.90

# Output as JSON
python run.py /path/to/project --json > report.json

# Show only summary
python run.py /path/to/project --summary
```

## Usage

See [docs/USAGE.md](docs/USAGE.md) for detailed usage instructions.

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for technical details on how the tool works.

## How It Works

1. **Parse**: Recursively scan Python files and extract functions/methods
2. **Normalize**: Transform ASTs to canonical form (variable names → placeholders, etc.)
3. **Extract Features**: Compute structural features for each function
4. **Compare**: Calculate similarity scores between function pairs
5. **Cluster**: Group similar functions into clone clusters
6. **Report**: Output results in human or machine-readable format

## Example Output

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

[Cluster 2] 2 functions, avg similarity: 89.30%
    - parse_config (22 lines)
      src/config/loader.py:15-37
    - load_settings (20 lines)
      src/settings/reader.py:8-28
```

## Development

```bash
# Run tests
pytest tests/ -v

# Run tests with coverage
pytest tests/ --cov=src --cov-report=term-missing

# Run linter
ruff check src/ tests/

# Run type checker
mypy src/ run.py
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes with tests
4. Run the test suite
5. Submit a pull request

## License

MIT License - see LICENSE file for details.
