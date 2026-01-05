"""
Unit tests for the reporter module.
"""

import json

import pytest

from src.normalizer import NormalizedFunction
from src.reporter import (
    ConsoleReporter,
    JSONReporter,
    format_function_header,
    format_location,
    generate_report,
    truncate_path,
)
from src.similarity import CloneCluster, SimilarityResult
from tests.test_similarity import create_normalized_function


class TestFormatLocation:
    """Tests for location formatting."""
    
    def test_format_location(self):
        """Test that format_location returns a properly formatted location string.
        
        Verifies that the location string contains the filename and uses
        colon separator for line numbers.
        """
        func = create_normalized_function("x = 1", "test")
        location = format_location(func)
        
        assert "test.py" in location
        assert ":" in location


class TestFormatFunctionHeader:
    """Tests for function header formatting."""
    
    def test_format_function_header(self):
        """Test that format_function_header returns a properly formatted header.
        
        Verifies that the header includes the function name and line count
        information.
        """
        func = create_normalized_function("x = 1", "my_function")
        header = format_function_header(func)
        
        assert "my_function" in header
        assert "lines" in header


class TestTruncatePath:
    """Tests for path truncation."""
    
    def test_short_path_unchanged(self):
        """Test that paths shorter than max_length are returned unchanged.
        
        Verifies that truncate_path does not modify paths that already fit
        within the specified maximum length.
        """
        path = "/short/path.py"
        assert truncate_path(path, 60) == path
    
    def test_long_path_truncated(self):
        """Test that paths longer than max_length are properly truncated.
        
        Verifies that:
        - The truncated path does not exceed max_length
        - The truncated path starts with ellipsis
        - The file extension is preserved
        """
        path = "/very/long/path/to/some/deeply/nested/file.py"
        truncated = truncate_path(path, 30)
        
        assert len(truncated) <= 30
        assert truncated.startswith("...")
        assert truncated.endswith(".py")
    
    def test_keeps_end_of_path(self):
        """Test that truncation preserves the end of the path including filename.
        
        Verifies that the most important part (filename) remains visible
        after truncation.
        """
        path = "/start/middle/end/file.py"
        truncated = truncate_path(path, 20)
        
        assert "file.py" in truncated


class TestConsoleReporter:
    """Tests for console output formatting."""
    
    def test_report_scan_summary(self):
        """Test that scan summary includes file and function counts.
        
        Verifies that the summary output contains the expected header
        and displays the correct file and function counts.
        """
        reporter = ConsoleReporter()
        summary = reporter.report_scan_summary(10, 50, [])
        
        assert "SCAN SUMMARY" in summary
        assert "10" in summary
        assert "50" in summary
    
    def test_report_scan_summary_with_errors(self):
        """Test that scan summary includes error count when errors are present.
        
        Verifies that parsing errors are counted and displayed in verbose mode.
        """
        reporter = ConsoleReporter(verbose=True)
        errors = ["Error 1", "Error 2"]
        summary = reporter.report_scan_summary(10, 50, errors)
        
        assert "2" in summary  # Error count
    
    def test_report_no_clones(self):
        """Test that appropriate message is shown when no clones are detected.
        
        Verifies that an empty result list produces a user-friendly message.
        """
        reporter = ConsoleReporter()
        output = reporter.report_similarity_pairs([])
        
        assert "No semantic clones" in output
    
    def test_report_similarity_pairs(self):
        """Test that similarity pairs are properly formatted in output.
        
        Verifies that the output includes the header and displays similarity
        scores as percentages.
        """
        func1 = create_normalized_function("x = 1\nreturn x", "func1")
        func2 = create_normalized_function("y = 2\nreturn y", "func2")
        
        func1.filepath = "file1.py"
        func2.filepath = "file2.py"
        
        result = SimilarityResult(
            func1=func1, func2=func2,
            jaccard_similarity=0.9,
            cosine_similarity=0.9,
            control_flow_similarity=0.9,
            shingle_similarity=0.9,
            combined_score=0.9,
            explanation="Very similar"
        )
        
        reporter = ConsoleReporter()
        output = reporter.report_similarity_pairs([result])
        
        assert "DETECTED CLONES" in output
        assert "90.00%" in output or "90%" in output or "0.90" in output
    
    def test_report_similarity_pairs_verbose(self):
        """Test that verbose mode includes detailed similarity breakdowns.
        
        Verifies that individual similarity metrics (Jaccard, Cosine, etc.)
        are displayed when verbose mode is enabled.
        """
        func1 = create_normalized_function("x = 1", "func1")
        func2 = create_normalized_function("y = 2", "func2")
        
        func1.filepath = "file1.py"
        func2.filepath = "file2.py"
        
        result = SimilarityResult(
            func1=func1, func2=func2,
            jaccard_similarity=0.85,
            cosine_similarity=0.9,
            control_flow_similarity=0.88,
            shingle_similarity=0.87,
            combined_score=0.875,
            explanation="Similar"
        )
        
        reporter = ConsoleReporter(verbose=True)
        output = reporter.report_similarity_pairs([result])
        
        assert "Jaccard" in output
        assert "Cosine" in output
    
    def test_report_clusters(self):
        """Test that clone clusters are properly formatted in output.
        
        Verifies that the output includes the cluster header and displays
        the number of functions in each cluster.
        """
        func1 = create_normalized_function("x = 1", "func1")
        func2 = create_normalized_function("y = 2", "func2")
        
        cluster = CloneCluster(
            functions=[func1, func2],
            avg_similarity=0.9,
            explanation="Test cluster"
        )
        
        reporter = ConsoleReporter()
        output = reporter.report_clusters([cluster])
        
        assert "CLONE CLUSTERS" in output
        assert "2 functions" in output
    
    def test_report_no_clusters(self):
        """Test that appropriate message is shown when no clusters exist.
        
        Verifies that an empty cluster list produces a user-friendly message.
        """
        reporter = ConsoleReporter()
        output = reporter.report_clusters([])
        
        assert "No clone clusters" in output
    
    def test_report_summary(self):
        """Test that summary output includes total clone pair count.
        
        Verifies that the summary section is present and displays the
        correct count of detected clone pairs.
        """
        func1 = create_normalized_function("x = 1", "func1")
        func2 = create_normalized_function("y = 2", "func2")
        
        result = SimilarityResult(
            func1=func1, func2=func2,
            jaccard_similarity=0.9,
            cosine_similarity=0.9,
            control_flow_similarity=0.9,
            shingle_similarity=0.9,
            combined_score=0.9,
            explanation="Similar"
        )
        
        cluster = CloneCluster(
            functions=[func1, func2],
            avg_similarity=0.9,
            explanation="Cluster"
        )
        
        reporter = ConsoleReporter()
        output = reporter.report_summary([result], [cluster])
        
        assert "SUMMARY" in output
        assert "1" in output  # Total pairs
    
    def test_report_summary_no_results(self):
        """Test that summary shows appropriate message when no clones found.
        
        Verifies that empty results produce a user-friendly summary message.
        """
        reporter = ConsoleReporter()
        output = reporter.report_summary([], [])
        
        assert "No semantic clones" in output
    
    def test_limit_results(self):
        """Test that result limiting works and shows remaining count.
        
        Verifies that when a limit is applied, only that many results are
        shown and a message indicates how many more exist.
        """
        func = create_normalized_function("x = 1", "func")
        
        results = []
        for i in range(10):
            f1 = create_normalized_function(f"x = {i}", f"func{i}")
            f2 = create_normalized_function(f"y = {i}", f"other{i}")
            f1.filepath = f"file{i}.py"
            f2.filepath = f"other{i}.py"
            results.append(SimilarityResult(
                func1=f1, func2=f2,
                jaccard_similarity=0.8,
                cosine_similarity=0.8,
                control_flow_similarity=0.8,
                shingle_similarity=0.8,
                combined_score=0.8,
                explanation="Similar"
            ))
        
        reporter = ConsoleReporter()
        output = reporter.report_similarity_pairs(results, limit=3)
        
        assert "... and 7 more pairs" in output


class TestJSONReporter:
    """Tests for JSON output."""
    
    def test_generate_json_report(self):
        """Test that JSON report contains all required sections.
        
        Verifies that the generated JSON output is valid and includes
        scan_info, summary, clone_pairs, and clusters sections.
        """
        func1 = create_normalized_function("x = 1\nreturn x", "func1")
        func2 = create_normalized_function("y = 2\nreturn y", "func2")
        
        result = SimilarityResult(
            func1=func1, func2=func2,
            jaccard_similarity=0.9,
            cosine_similarity=0.9,
            control_flow_similarity=0.9,
            shingle_similarity=0.9,
            combined_score=0.9,
            explanation="Similar"
        )
        
        cluster = CloneCluster(
            functions=[func1, func2],
            avg_similarity=0.9,
            explanation="Cluster"
        )
        
        scan_info = {
            "path": "/test",
            "file_count": 5,
            "function_count": 20,
        }
        
        reporter = JSONReporter()
        json_output = reporter.generate_report([result], [cluster], scan_info)
        
        # Parse to verify valid JSON
        data = json.loads(json_output)
        
        assert "scan_info" in data
        assert "summary" in data
        assert "clone_pairs" in data
        assert "clusters" in data
    
    def test_json_has_all_scores(self):
        """Test that JSON output includes all individual similarity scores.
        
        Verifies that the scores object contains combined, jaccard, cosine,
        control_flow, and shingle similarity values.
        """
        func1 = create_normalized_function("x = 1", "func1")
        func2 = create_normalized_function("y = 2", "func2")
        
        result = SimilarityResult(
            func1=func1, func2=func2,
            jaccard_similarity=0.85,
            cosine_similarity=0.90,
            control_flow_similarity=0.88,
            shingle_similarity=0.87,
            combined_score=0.875,
            explanation="Similar"
        )
        
        reporter = JSONReporter()
        json_output = reporter.generate_report([result], [], {})
        data = json.loads(json_output)
        
        scores = data["clone_pairs"][0]["scores"]
        assert "combined" in scores
        assert "jaccard" in scores
        assert "cosine" in scores
        assert "control_flow" in scores
        assert "shingle" in scores
    
    def test_json_function_info(self):
        """Test that _function_to_dict returns complete function metadata.
        
        Verifies that the dictionary includes name, filepath, start_line,
        and complexity fields.
        """
        func = create_normalized_function("x = 1", "my_func")
        
        reporter = JSONReporter()
        func_dict = reporter._function_to_dict(func)
        
        assert func_dict["name"] == "my_func"
        assert "filepath" in func_dict
        assert "start_line" in func_dict
        assert "complexity" in func_dict


class TestGenerateReport:
    """Tests for the main report generation function."""
    
    def test_generate_console_report(self):
        """Test that generate_report produces console output by default.
        
        Verifies that when json_output is False, the report includes
        the SCAN SUMMARY header in human-readable format.
        """
        scan_info = {"file_count": 5, "function_count": 20, "errors": []}
        
        report = generate_report(
            results=[],
            clusters=[],
            scan_info=scan_info,
            json_output=False
        )
        
        assert "SCAN SUMMARY" in report
    
    def test_generate_json_report(self):
        """Test that generate_report produces valid JSON when requested.
        
        Verifies that when json_output is True, the output is valid JSON
        containing the expected structure.
        """
        scan_info = {"file_count": 5, "function_count": 20}
        
        report = generate_report(
            results=[],
            clusters=[],
            scan_info=scan_info,
            json_output=True
        )
        
        # Should be valid JSON
        data = json.loads(report)
        assert "scan_info" in data
    
    def test_generate_summary_report(self):
        """Test that generate_report respects summary_only flag.
        
        Verifies that when summary_only is True, only the summary section
        is included in the output.
        """
        scan_info = {"file_count": 5, "function_count": 20, "errors": []}
        
        report = generate_report(
            results=[],
            clusters=[],
            scan_info=scan_info,
            summary_only=True
        )
        
        assert "SUMMARY" in report
    
    def test_generate_verbose_report(self):
        """Test that generate_report includes detailed metrics in verbose mode.
        
        Verifies that when verbose is True, individual similarity metrics
        like Jaccard are displayed in the output.
        """
        func1 = create_normalized_function("x = 1", "func1")
        func2 = create_normalized_function("y = 2", "func2")
        func1.filepath = "file1.py"
        func2.filepath = "file2.py"
        
        result = SimilarityResult(
            func1=func1, func2=func2,
            jaccard_similarity=0.85,
            cosine_similarity=0.9,
            control_flow_similarity=0.88,
            shingle_similarity=0.87,
            combined_score=0.875,
            explanation="Similar"
        )
        
        scan_info = {"file_count": 5, "function_count": 20, "errors": []}
        
        report = generate_report(
            results=[result],
            clusters=[],
            scan_info=scan_info,
            verbose=True
        )
        
        assert "Jaccard" in report
