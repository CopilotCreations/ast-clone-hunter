"""
Integration tests for the CLI entry point.
"""

import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pytest

from run import main, parse_args, validate_args


class TestParseArgs:
    """Tests for argument parsing."""
    
    def test_required_path(self):
        """Test that path argument is required."""
        with pytest.raises(SystemExit):
            parse_args([])
    
    def test_path_only(self):
        """Test parsing with only path."""
        args = parse_args(["/some/path"])
        assert args.path == "/some/path"
        assert args.min_similarity == 0.85
        assert args.min_lines == 3
    
    def test_min_similarity_flag(self):
        """Test --min-similarity flag."""
        args = parse_args(["/path", "--min-similarity", "0.90"])
        assert args.min_similarity == 0.90
    
    def test_min_lines_flag(self):
        """Test --min-lines flag."""
        args = parse_args(["/path", "--min-lines", "10"])
        assert args.min_lines == 10
    
    def test_json_flag(self):
        """Test --json flag."""
        args = parse_args(["/path", "--json"])
        assert args.json is True
    
    def test_summary_flag(self):
        """Test --summary flag."""
        args = parse_args(["/path", "--summary"])
        assert args.summary is True
    
    def test_verbose_flag(self):
        """Test --verbose flag."""
        args = parse_args(["/path", "--verbose"])
        assert args.verbose is True
    
    def test_verbose_short_flag(self):
        """Test -v flag."""
        args = parse_args(["/path", "-v"])
        assert args.verbose is True
    
    def test_limit_flag(self):
        """Test --limit flag."""
        args = parse_args(["/path", "--limit", "5"])
        assert args.limit == 5
    
    def test_include_tests_flag(self):
        """Test --include-tests flag."""
        args = parse_args(["/path", "--include-tests"])
        assert args.include_tests is True
    
    def test_no_filter_flag(self):
        """Test --no-filter flag."""
        args = parse_args(["/path", "--no-filter"])
        assert args.no_filter is True
    
    def test_combined_flags(self):
        """Test combining multiple flags."""
        args = parse_args([
            "/path",
            "--min-similarity", "0.75",
            "--min-lines", "5",
            "--json",
            "--verbose",
            "--limit", "10"
        ])
        
        assert args.min_similarity == 0.75
        assert args.min_lines == 5
        assert args.json is True
        assert args.verbose is True
        assert args.limit == 10


class TestValidateArgs:
    """Tests for argument validation."""
    
    def test_nonexistent_path(self, capsys):
        """Test validation fails for nonexistent path."""
        args = parse_args(["/nonexistent/path"])
        
        result = validate_args(args)
        
        assert result is False
        captured = capsys.readouterr()
        assert "does not exist" in captured.err
    
    def test_invalid_similarity_high(self, tmp_path, capsys):
        """Test validation fails for similarity > 1.0."""
        args = parse_args([str(tmp_path), "--min-similarity", "1.5"])
        
        result = validate_args(args)
        
        assert result is False
        captured = capsys.readouterr()
        assert "between 0.0 and 1.0" in captured.err
    
    def test_invalid_similarity_low(self, tmp_path, capsys):
        """Test validation fails for similarity < 0.0."""
        args = parse_args([str(tmp_path), "--min-similarity", "-0.5"])
        
        result = validate_args(args)
        
        assert result is False
        captured = capsys.readouterr()
        assert "between 0.0 and 1.0" in captured.err
    
    def test_invalid_min_lines(self, tmp_path, capsys):
        """Test validation fails for min_lines < 1."""
        args = parse_args([str(tmp_path), "--min-lines", "0"])
        
        result = validate_args(args)
        
        assert result is False
        captured = capsys.readouterr()
        assert "at least 1" in captured.err
    
    def test_valid_args(self, tmp_path):
        """Test validation passes for valid args."""
        args = parse_args([str(tmp_path)])
        
        result = validate_args(args)
        
        assert result is True


class TestMainFunction:
    """Tests for the main entry point."""
    
    def test_main_with_empty_directory(self, tmp_path, capsys):
        """Test main with empty directory."""
        result = main([str(tmp_path)])
        
        assert result == 0
        captured = capsys.readouterr()
        assert "No functions found" in captured.out
    
    def test_main_with_single_function(self, tmp_path, capsys):
        """Test main with a single function."""
        test_file = tmp_path / "test.py"
        test_file.write_text("""
def hello():
    x = 1
    y = 2
    return x + y
""")
        
        result = main([str(tmp_path)])
        
        assert result == 0
        captured = capsys.readouterr()
        assert "1 functions" in captured.out or "No semantic clones" in captured.out
    
    def test_main_with_clones(self, tmp_path, capsys):
        """Test main with detectable clones."""
        test_file = tmp_path / "test.py"
        test_file.write_text("""
def function_a(x, y):
    result = x + y
    if result > 10:
        return result * 2
    return result

def function_b(a, b):
    value = a + b
    if value > 10:
        return value * 2
    return value
""")
        
        result = main([str(tmp_path), "--min-similarity", "0.80"])
        
        assert result == 0
        captured = capsys.readouterr()
        # Should detect the similar functions
        assert "SCAN SUMMARY" in captured.out
    
    def test_main_json_output(self, tmp_path, capsys):
        """Test main with JSON output."""
        test_file = tmp_path / "test.py"
        test_file.write_text("""
def hello():
    x = 1
    return x
""")
        
        result = main([str(tmp_path), "--json"])
        
        assert result == 0
        captured = capsys.readouterr()
        
        # Output should be valid JSON
        data = json.loads(captured.out)
        assert "scan_info" in data
    
    def test_main_summary_output(self, tmp_path, capsys):
        """Test main with summary output."""
        test_file = tmp_path / "test.py"
        test_file.write_text("""
def hello():
    x = 1
    return x
""")
        
        result = main([str(tmp_path), "--summary"])
        
        assert result == 0
        captured = capsys.readouterr()
        assert "SUMMARY" in captured.out
    
    def test_main_invalid_path(self, capsys):
        """Test main with invalid path."""
        result = main(["/nonexistent/path"])
        
        assert result == 1
    
    def test_main_includes_elapsed_time(self, tmp_path, capsys):
        """Test that main output includes elapsed time."""
        test_file = tmp_path / "test.py"
        test_file.write_text("def f(): pass")
        
        result = main([str(tmp_path), "--min-lines", "1"])
        
        assert result == 0
        captured = capsys.readouterr()
        assert "seconds" in captured.out
    
    def test_main_with_syntax_error_file(self, tmp_path, capsys):
        """Test main handles syntax errors gracefully."""
        good_file = tmp_path / "good.py"
        good_file.write_text("def good():\n    return 1")
        
        bad_file = tmp_path / "bad.py"
        bad_file.write_text("def broken(")
        
        result = main([str(tmp_path), "--min-lines", "1"])
        
        # Should complete successfully despite bad file
        assert result == 0
