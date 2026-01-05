#!/usr/bin/env python3
"""
Semantic Clone Detector - Entry Point

A static analysis tool for detecting semantically similar (near-duplicate)
code across a Python repository using AST-based analysis.

Usage:
    python run.py /path/to/repo [options]
    
For full usage information:
    python run.py --help
"""

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional

from src.normalizer import normalize_function
from src.parser import FunctionInfo, discover_python_files, parse_repository
from src.reporter import generate_report
from src.similarity import cluster_clones, find_similar_pairs


def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command line arguments.

    Args:
        args: List of command line arguments to parse. If None, uses sys.argv.

    Returns:
        Parsed arguments as a Namespace object containing all CLI options.
    """
    parser = argparse.ArgumentParser(
        prog="semantic_clones",
        description="Detect semantically similar code in Python repositories",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py ./my_project
  python run.py ./my_project --min-similarity 0.90
  python run.py ./my_project --json > report.json
  python run.py ./my_project --summary --min-lines 10
        """
    )
    
    parser.add_argument(
        "path",
        type=str,
        help="Path to repository or directory to scan"
    )
    
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=0.85,
        help="Minimum similarity threshold (0.0-1.0, default: 0.85)"
    )
    
    parser.add_argument(
        "--min-lines",
        type=int,
        default=3,
        help="Minimum function lines to consider (default: 3)"
    )
    
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON"
    )
    
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Show only summary, not full clone list"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show detailed similarity metrics"
    )
    
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of results displayed"
    )
    
    parser.add_argument(
        "--include-tests",
        action="store_true",
        help="Include test files in analysis"
    )
    
    parser.add_argument(
        "--no-filter",
        action="store_true",
        help="Disable quick filtering (slower but more thorough)"
    )
    
    return parser.parse_args(args)


def validate_args(args: argparse.Namespace) -> bool:
    """Validate command line arguments.

    Checks that the provided path exists, similarity threshold is in valid
    range (0.0-1.0), and minimum lines is at least 1.

    Args:
        args: Parsed command line arguments to validate.

    Returns:
        True if all arguments are valid, False otherwise.
    """
    if not Path(args.path).exists():
        print(f"Error: Path does not exist: {args.path}", file=sys.stderr)
        return False
    
    if not 0.0 <= args.min_similarity <= 1.0:
        print(f"Error: --min-similarity must be between 0.0 and 1.0", file=sys.stderr)
        return False
    
    if args.min_lines < 1:
        print(f"Error: --min-lines must be at least 1", file=sys.stderr)
        return False
    
    return True


def main(args: Optional[List[str]] = None) -> int:
    """Main entry point for the semantic clone detector.

    Orchestrates the full clone detection pipeline: parses the repository,
    normalizes functions, finds similar pairs, clusters clones, and
    generates a report.

    Args:
        args: Command line arguments. If None, uses sys.argv.

    Returns:
        Exit code: 0 for success, 1 for validation error.
    """
    parsed_args = parse_args(args)
    
    if not validate_args(parsed_args):
        return 1
    
    start_time = time.time()
    
    # Parse repository
    if not parsed_args.json:
        print(f"Scanning: {parsed_args.path}")
    
    functions, errors = parse_repository(
        parsed_args.path,
        min_lines=parsed_args.min_lines,
        include_tests=parsed_args.include_tests
    )
    
    if not functions:
        if not parsed_args.json:
            print("No functions found to analyze.")
        return 0
    
    if not parsed_args.json:
        print(f"Found {len(functions)} functions to analyze...")
    
    # Normalize functions
    normalized = []
    for func in functions:
        try:
            norm = normalize_function(
                func.ast_node,
                func.qualified_name,
                func.filepath,
                func.start_line,
                func.end_line
            )
            normalized.append(norm)
        except Exception as e:
            errors.append(f"Failed to normalize {func.qualified_name}: {e}")
    
    if not normalized:
        if not parsed_args.json:
            print("No functions could be normalized.")
        return 0
    
    # Find similar pairs
    if not parsed_args.json:
        print(f"Comparing {len(normalized)} functions...")
    
    similar_pairs = find_similar_pairs(
        normalized,
        threshold=parsed_args.min_similarity,
        use_quick_filter=not parsed_args.no_filter
    )
    
    # Cluster clones
    clusters = cluster_clones(similar_pairs, threshold=parsed_args.min_similarity)
    
    elapsed_time = time.time() - start_time
    
    # Count unique files
    file_count = len(set(f.filepath for f in functions))
    
    # Generate report
    scan_info = {
        "path": parsed_args.path,
        "file_count": file_count,
        "function_count": len(functions),
        "normalized_count": len(normalized),
        "errors": errors,
        "threshold": parsed_args.min_similarity,
        "min_lines": parsed_args.min_lines,
        "elapsed_seconds": elapsed_time,
    }
    
    report = generate_report(
        results=similar_pairs,
        clusters=clusters,
        scan_info=scan_info,
        json_output=parsed_args.json,
        summary_only=parsed_args.summary,
        verbose=parsed_args.verbose,
        limit=parsed_args.limit
    )
    
    print(report)
    
    if not parsed_args.json:
        print(f"\nCompleted in {elapsed_time:.2f} seconds")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
