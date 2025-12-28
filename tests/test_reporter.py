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
        """Test location string formatting."""
        func = create_normalized_function("x = 1", "test")
        location = format_location(func)
        
        assert "test.py" in location
        assert ":" in location


class TestFormatFunctionHeader:
    """Tests for function header formatting."""
    
    def test_format_function_header(self):
        """Test function header formatting."""
        func = create_normalized_function("x = 1", "my_function")
        header = format_function_header(func)
        
        assert "my_function" in header
        assert "lines" in header


class TestTruncatePath:
    """Tests for path truncation."""
    
    def test_short_path_unchanged(self):
        """Test that short paths are not truncated."""
        path = "/short/path.py"
        assert truncate_path(path, 60) == path
    
    def test_long_path_truncated(self):
        """Test that long paths are truncated."""
        path = "/very/long/path/to/some/deeply/nested/file.py"
        truncated = truncate_path(path, 30)
        
        assert len(truncated) <= 30
        assert truncated.startswith("...")
        assert truncated.endswith(".py")
    
    def test_keeps_end_of_path(self):
        """Test that truncation keeps the end."""
        path = "/start/middle/end/file.py"
        truncated = truncate_path(path, 20)
        
        assert "file.py" in truncated


class TestConsoleReporter:
    """Tests for console output formatting."""
    
    def test_report_scan_summary(self):
        """Test scan summary output."""
        reporter = ConsoleReporter()
        summary = reporter.report_scan_summary(10, 50, [])
        
        assert "SCAN SUMMARY" in summary
        assert "10" in summary
        assert "50" in summary
    
    def test_report_scan_summary_with_errors(self):
        """Test scan summary with errors."""
        reporter = ConsoleReporter(verbose=True)
        errors = ["Error 1", "Error 2"]
        summary = reporter.report_scan_summary(10, 50, errors)
        
        assert "2" in summary  # Error count
    
    def test_report_no_clones(self):
        """Test output when no clones detected."""
        reporter = ConsoleReporter()
        output = reporter.report_similarity_pairs([])
        
        assert "No semantic clones" in output
    
    def test_report_similarity_pairs(self):
        """Test similarity pairs output."""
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
        """Test verbose similarity pairs output."""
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
        """Test cluster output."""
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
        """Test output when no clusters."""
        reporter = ConsoleReporter()
        output = reporter.report_clusters([])
        
        assert "No clone clusters" in output
    
    def test_report_summary(self):
        """Test summary output."""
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
        """Test summary with no results."""
        reporter = ConsoleReporter()
        output = reporter.report_summary([], [])
        
        assert "No semantic clones" in output
    
    def test_limit_results(self):
        """Test limiting displayed results."""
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
        """Test JSON report generation."""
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
        """Test that JSON includes all similarity scores."""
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
        """Test that JSON includes function info."""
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
        """Test generating console report."""
        scan_info = {"file_count": 5, "function_count": 20, "errors": []}
        
        report = generate_report(
            results=[],
            clusters=[],
            scan_info=scan_info,
            json_output=False
        )
        
        assert "SCAN SUMMARY" in report
    
    def test_generate_json_report(self):
        """Test generating JSON report."""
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
        """Test generating summary-only report."""
        scan_info = {"file_count": 5, "function_count": 20, "errors": []}
        
        report = generate_report(
            results=[],
            clusters=[],
            scan_info=scan_info,
            summary_only=True
        )
        
        assert "SUMMARY" in report
    
    def test_generate_verbose_report(self):
        """Test generating verbose report."""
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
