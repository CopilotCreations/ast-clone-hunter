"""
Reporter module for formatting and outputting clone detection results.

This module handles:
- Console output formatting
- JSON output generation
- Summary reports
- Detailed clone information
"""

import json
from dataclasses import asdict
from typing import Any, Dict, List, Optional

from .normalizer import NormalizedFunction
from .similarity import CloneCluster, SimilarityResult


def format_location(func: NormalizedFunction) -> str:
    """Format a function's location for display.

    Args:
        func: The normalized function to format location for.

    Returns:
        A string in the format "filepath:start_line-end_line".
    """
    return f"{func.filepath}:{func.start_line}-{func.end_line}"


def format_function_header(func: NormalizedFunction) -> str:
    """Format a function's header for display.

    Args:
        func: The normalized function to format header for.

    Returns:
        A string containing the qualified name and line count.
    """
    return f"{func.qualified_name} ({func.line_count} lines)"


def truncate_path(path: str, max_length: int = 60) -> str:
    """Truncate a file path for display, keeping the end.

    Args:
        path: The file path to truncate.
        max_length: Maximum length of the returned string. Defaults to 60.

    Returns:
        The original path if within max_length, otherwise a truncated
        version with "..." prefix preserving the end of the path.
    """
    if len(path) <= max_length:
        return path
    return "..." + path[-(max_length - 3):]


class ConsoleReporter:
    """Formats and outputs results to the console."""
    
    def __init__(self, verbose: bool = False, color: bool = True):
        """Initialize the console reporter.

        Args:
            verbose: If True, show detailed metrics in output. Defaults to False.
            color: If True, enable color output. Defaults to True.
        """
        self.verbose = verbose
        self.color = color
    
    def _header(self, text: str) -> str:
        """Format a section header.

        Args:
            text: The header text to format.

        Returns:
            A formatted header string with decorative lines.
        """
        line = "=" * 70
        return f"\n{line}\n{text}\n{line}\n"
    
    def _subheader(self, text: str) -> str:
        """Format a subsection header.

        Args:
            text: The subheader text to format.

        Returns:
            A formatted subheader string with dashes.
        """
        return f"\n--- {text} ---\n"
    
    def report_scan_summary(self, file_count: int, function_count: int,
                            errors: List[str]) -> str:
        """Generate scan summary output.

        Args:
            file_count: Number of files scanned.
            function_count: Number of functions found.
            errors: List of parse error messages.

        Returns:
            A formatted string summarizing the scan results.
        """
        lines = [self._header("SCAN SUMMARY")]
        lines.append(f"  Files scanned:     {file_count}")
        lines.append(f"  Functions found:   {function_count}")
        
        if errors:
            lines.append(f"  Parse errors:      {len(errors)}")
            if self.verbose:
                for error in errors:
                    lines.append(f"    - {error}")
        
        return "\n".join(lines)
    
    def report_similarity_pairs(self, results: List[SimilarityResult],
                                 limit: Optional[int] = None) -> str:
        """Generate similarity pairs output.

        Args:
            results: List of similarity results to display.
            limit: Maximum number of pairs to display. Defaults to None (all).

        Returns:
            A formatted string listing clone pairs with similarity scores.
        """
        if not results:
            return "\nNo semantic clones detected.\n"
        
        lines = [self._header(f"DETECTED CLONES ({len(results)} pairs)")]
        
        display_results = results[:limit] if limit else results
        
        for i, result in enumerate(display_results, 1):
            lines.append(f"\n[{i}] Similarity: {result.combined_score:.2%}")
            lines.append(f"    Function 1: {format_function_header(result.func1)}")
            lines.append(f"               {truncate_path(format_location(result.func1))}")
            lines.append(f"    Function 2: {format_function_header(result.func2)}")
            lines.append(f"               {truncate_path(format_location(result.func2))}")
            lines.append(f"    Reason: {result.explanation}")
            
            if self.verbose:
                lines.append(f"    Details:")
                lines.append(f"      - Jaccard:       {result.jaccard_similarity:.2%}")
                lines.append(f"      - Cosine:        {result.cosine_similarity:.2%}")
                lines.append(f"      - Control Flow:  {result.control_flow_similarity:.2%}")
                lines.append(f"      - Shingle:       {result.shingle_similarity:.2%}")
        
        if limit and len(results) > limit:
            lines.append(f"\n  ... and {len(results) - limit} more pairs")
        
        return "\n".join(lines)
    
    def report_clusters(self, clusters: List[CloneCluster],
                        limit: Optional[int] = None) -> str:
        """Generate cluster summary output.

        Args:
            clusters: List of clone clusters to display.
            limit: Maximum number of clusters to display. Defaults to None (all).

        Returns:
            A formatted string listing clone clusters with their functions.
        """
        if not clusters:
            return "\nNo clone clusters detected.\n"
        
        lines = [self._header(f"CLONE CLUSTERS ({len(clusters)} groups)")]
        
        display_clusters = clusters[:limit] if limit else clusters
        
        for i, cluster in enumerate(display_clusters, 1):
            lines.append(f"\n[Cluster {i}] {cluster.size} functions, "
                        f"avg similarity: {cluster.avg_similarity:.2%}")
            
            for func in cluster.functions:
                lines.append(f"    - {format_function_header(func)}")
                lines.append(f"      {truncate_path(format_location(func))}")
        
        if limit and len(clusters) > limit:
            lines.append(f"\n  ... and {len(clusters) - limit} more clusters")
        
        return "\n".join(lines)
    
    def report_summary(self, results: List[SimilarityResult],
                       clusters: List[CloneCluster]) -> str:
        """Generate a brief summary output.

        Args:
            results: List of similarity results for statistics.
            clusters: List of clone clusters for statistics.

        Returns:
            A formatted string with summary statistics and top clone pairs.
        """
        lines = [self._header("SUMMARY")]
        
        if not results:
            lines.append("  No semantic clones detected.")
            return "\n".join(lines)
        
        lines.append(f"  Total clone pairs:     {len(results)}")
        lines.append(f"  Clone clusters:        {len(clusters)}")
        
        if results:
            avg_sim = sum(r.combined_score for r in results) / len(results)
            max_sim = max(r.combined_score for r in results)
            lines.append(f"  Average similarity:    {avg_sim:.2%}")
            lines.append(f"  Highest similarity:    {max_sim:.2%}")
        
        if clusters:
            largest_cluster = max(clusters, key=lambda c: c.size)
            lines.append(f"  Largest cluster:       {largest_cluster.size} functions")
        
        # Top clone pairs
        if results:
            lines.append(self._subheader("TOP CLONE PAIRS"))
            for i, result in enumerate(results[:5], 1):
                lines.append(f"  {i}. {result.combined_score:.2%}: "
                           f"{result.func1.qualified_name} <-> {result.func2.qualified_name}")
        
        return "\n".join(lines)


class JSONReporter:
    """Generates JSON output for machine processing."""
    
    def _function_to_dict(self, func: NormalizedFunction) -> Dict[str, Any]:
        """Convert a NormalizedFunction to a JSON-serializable dict.

        Args:
            func: The normalized function to convert.

        Returns:
            A dictionary containing function metadata suitable for JSON output.
        """
        return {
            "name": func.original_name,
            "qualified_name": func.qualified_name,
            "filepath": func.filepath,
            "start_line": func.start_line,
            "end_line": func.end_line,
            "line_count": func.line_count,
            "complexity": func.complexity_score,
            "arity": func.arity,
            "has_return": func.has_return,
            "is_async": func.is_async,
            "control_flow_signature": list(func.control_flow_signature),
            "node_frequency": dict(func.node_frequency),
        }
    
    def _similarity_to_dict(self, result: SimilarityResult) -> Dict[str, Any]:
        """Convert a SimilarityResult to a JSON-serializable dict.

        Args:
            result: The similarity result to convert.

        Returns:
            A dictionary containing similarity data suitable for JSON output.
        """
        return {
            "function1": self._function_to_dict(result.func1),
            "function2": self._function_to_dict(result.func2),
            "scores": {
                "combined": result.combined_score,
                "jaccard": result.jaccard_similarity,
                "cosine": result.cosine_similarity,
                "control_flow": result.control_flow_similarity,
                "shingle": result.shingle_similarity,
            },
            "explanation": result.explanation,
        }
    
    def _cluster_to_dict(self, cluster: CloneCluster) -> Dict[str, Any]:
        """Convert a CloneCluster to a JSON-serializable dict.

        Args:
            cluster: The clone cluster to convert.

        Returns:
            A dictionary containing cluster data suitable for JSON output.
        """
        return {
            "size": cluster.size,
            "avg_similarity": cluster.avg_similarity,
            "explanation": cluster.explanation,
            "functions": [self._function_to_dict(f) for f in cluster.functions],
        }
    
    def generate_report(self, 
                        results: List[SimilarityResult],
                        clusters: List[CloneCluster],
                        scan_info: Dict[str, Any]) -> str:
        """
        Generate complete JSON report.
        
        Args:
            results: List of similarity results
            clusters: List of clone clusters
            scan_info: Scan metadata (files, functions, errors, etc.)
            
        Returns:
            JSON string
        """
        report = {
            "scan_info": scan_info,
            "summary": {
                "total_pairs": len(results),
                "total_clusters": len(clusters),
                "avg_similarity": (
                    sum(r.combined_score for r in results) / len(results)
                    if results else 0.0
                ),
                "max_similarity": max((r.combined_score for r in results), default=0.0),
            },
            "clone_pairs": [self._similarity_to_dict(r) for r in results],
            "clusters": [self._cluster_to_dict(c) for c in clusters],
        }
        
        return json.dumps(report, indent=2)


def generate_report(
    results: List[SimilarityResult],
    clusters: List[CloneCluster],
    scan_info: Dict[str, Any],
    json_output: bool = False,
    summary_only: bool = False,
    verbose: bool = False,
    limit: Optional[int] = None
) -> str:
    """
    Generate a formatted report of clone detection results.
    
    Args:
        results: List of similarity results
        clusters: List of clone clusters
        scan_info: Scan metadata
        json_output: Output as JSON
        summary_only: Only show summary
        verbose: Show detailed metrics
        limit: Limit number of results shown
        
    Returns:
        Formatted report string
    """
    if json_output:
        reporter = JSONReporter()
        return reporter.generate_report(results, clusters, scan_info)
    
    console = ConsoleReporter(verbose=verbose)
    
    parts = []
    
    # Scan summary
    parts.append(console.report_scan_summary(
        scan_info.get("file_count", 0),
        scan_info.get("function_count", 0),
        scan_info.get("errors", [])
    ))
    
    if summary_only:
        parts.append(console.report_summary(results, clusters))
    else:
        parts.append(console.report_clusters(clusters, limit))
        parts.append(console.report_similarity_pairs(results, limit))
    
    return "\n".join(parts)
