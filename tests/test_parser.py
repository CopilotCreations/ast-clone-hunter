"""
Unit tests for the parser module.
"""

import ast
import os
import tempfile
from pathlib import Path
from unittest import mock

import pytest

from src.parser import (
    FunctionInfo,
    discover_python_files,
    extract_functions,
    get_end_line,
    get_source_segment,
    is_excluded_dir,
    is_excluded_file,
    parse_file,
    parse_repository,
)


class TestFunctionInfo:
    """Tests for the FunctionInfo dataclass."""
    
    def test_qualified_name_with_class(self):
        """Test qualified name includes class name."""
        func = FunctionInfo(
            name="method",
            filepath="test.py",
            start_line=1,
            end_line=5,
            ast_node=ast.FunctionDef(
                name="method", args=ast.arguments(
                    posonlyargs=[], args=[], kwonlyargs=[],
                    kw_defaults=[], defaults=[]
                ),
                body=[], decorator_list=[]
            ),
            class_name="MyClass"
        )
        assert func.qualified_name == "MyClass.method"
    
    def test_qualified_name_without_class(self):
        """Test qualified name for standalone function."""
        func = FunctionInfo(
            name="my_function",
            filepath="test.py",
            start_line=1,
            end_line=5,
            ast_node=ast.FunctionDef(
                name="my_function", args=ast.arguments(
                    posonlyargs=[], args=[], kwonlyargs=[],
                    kw_defaults=[], defaults=[]
                ),
                body=[], decorator_list=[]
            ),
        )
        assert func.qualified_name == "my_function"
    
    def test_location(self):
        """Test location formatting."""
        func = FunctionInfo(
            name="func",
            filepath="/path/to/file.py",
            start_line=10,
            end_line=20,
            ast_node=ast.FunctionDef(
                name="func", args=ast.arguments(
                    posonlyargs=[], args=[], kwonlyargs=[],
                    kw_defaults=[], defaults=[]
                ),
                body=[], decorator_list=[]
            ),
        )
        assert func.location == "/path/to/file.py:10-20"
    
    def test_line_count(self):
        """Test line count calculation."""
        func = FunctionInfo(
            name="func",
            filepath="test.py",
            start_line=5,
            end_line=15,
            ast_node=ast.FunctionDef(
                name="func", args=ast.arguments(
                    posonlyargs=[], args=[], kwonlyargs=[],
                    kw_defaults=[], defaults=[]
                ),
                body=[], decorator_list=[]
            ),
        )
        assert func.line_count == 11


class TestExclusions:
    """Tests for exclusion logic."""
    
    def test_excluded_dirs(self):
        """Test that common exclusion directories are recognized."""
        assert is_excluded_dir("__pycache__")
        assert is_excluded_dir(".git")
        assert is_excluded_dir("venv")
        assert is_excluded_dir("node_modules")
        assert is_excluded_dir(".venv")
    
    def test_non_excluded_dirs(self):
        """Test that normal directories are not excluded."""
        assert not is_excluded_dir("src")
        assert not is_excluded_dir("lib")
        assert not is_excluded_dir("utils")
    
    def test_hidden_dirs_excluded(self):
        """Test that hidden directories are excluded."""
        assert is_excluded_dir(".hidden")
        assert is_excluded_dir(".config")
    
    def test_excluded_files(self):
        """Test that special files are excluded."""
        assert is_excluded_file("setup.py")
        assert is_excluded_file("conftest.py")
        assert is_excluded_file("__init__.py")
    
    def test_non_excluded_files(self):
        """Test that normal files are not excluded."""
        assert not is_excluded_file("main.py")
        assert not is_excluded_file("utils.py")


class TestDiscoverPythonFiles:
    """Tests for file discovery."""
    
    def test_discover_single_file(self, tmp_path):
        """Test discovering a single Python file."""
        test_file = tmp_path / "test.py"
        test_file.write_text("# test")
        
        files = list(discover_python_files(str(test_file)))
        assert len(files) == 1
        assert files[0] == test_file
    
    def test_discover_directory(self, tmp_path):
        """Test discovering files in a directory."""
        (tmp_path / "file1.py").write_text("# file1")
        (tmp_path / "file2.py").write_text("# file2")
        (tmp_path / "not_python.txt").write_text("text")
        
        files = list(discover_python_files(str(tmp_path)))
        assert len(files) == 2
        assert all(f.suffix == ".py" for f in files)
    
    def test_discover_recursive(self, tmp_path):
        """Test recursive directory scanning."""
        (tmp_path / "file1.py").write_text("# root")
        subdir = tmp_path / "subdir"
        subdir.mkdir()
        (subdir / "file2.py").write_text("# subdir")
        
        files = list(discover_python_files(str(tmp_path)))
        assert len(files) == 2
    
    def test_skip_excluded_dirs(self, tmp_path):
        """Test that excluded directories are skipped."""
        (tmp_path / "file1.py").write_text("# good")
        pycache = tmp_path / "__pycache__"
        pycache.mkdir()
        (pycache / "cached.py").write_text("# cached")
        
        files = list(discover_python_files(str(tmp_path)))
        assert len(files) == 1
    
    def test_skip_test_files_by_default(self, tmp_path):
        """Test that test files are skipped by default."""
        (tmp_path / "main.py").write_text("# main")
        (tmp_path / "test_main.py").write_text("# test")
        
        files = list(discover_python_files(str(tmp_path)))
        assert len(files) == 1
    
    def test_include_test_files(self, tmp_path):
        """Test including test files when requested."""
        (tmp_path / "main.py").write_text("# main")
        (tmp_path / "test_main.py").write_text("# test")
        
        files = list(discover_python_files(str(tmp_path), include_tests=True))
        assert len(files) == 2
    
    def test_nonexistent_path(self):
        """Test handling of nonexistent path."""
        with pytest.raises(FileNotFoundError):
            list(discover_python_files("/nonexistent/path"))


class TestParseFile:
    """Tests for file parsing."""
    
    def test_parse_valid_file(self, tmp_path):
        """Test parsing a valid Python file."""
        test_file = tmp_path / "valid.py"
        test_file.write_text("def hello(): pass")
        
        tree = parse_file(test_file)
        assert tree is not None
        assert isinstance(tree, ast.Module)
    
    def test_parse_syntax_error(self, tmp_path):
        """Test handling of syntax errors."""
        test_file = tmp_path / "invalid.py"
        test_file.write_text("def broken( pass")
        
        tree = parse_file(test_file)
        assert tree is None
    
    def test_parse_empty_file(self, tmp_path):
        """Test parsing an empty file."""
        test_file = tmp_path / "empty.py"
        test_file.write_text("")
        
        tree = parse_file(test_file)
        assert tree is not None


class TestExtractFunctions:
    """Tests for function extraction."""
    
    def test_extract_simple_function(self, tmp_path):
        """Test extracting a simple function."""
        test_file = tmp_path / "simple.py"
        test_file.write_text("def hello():\n    print('hello')\n")
        
        tree = parse_file(test_file)
        functions = extract_functions(tree, test_file)
        
        assert len(functions) == 1
        assert functions[0].name == "hello"
        assert functions[0].class_name is None
    
    def test_extract_class_method(self, tmp_path):
        """Test extracting a class method."""
        test_file = tmp_path / "class.py"
        test_file.write_text("""
class MyClass:
    def method(self):
        pass
""")
        
        tree = parse_file(test_file)
        functions = extract_functions(tree, test_file)
        
        assert len(functions) == 1
        assert functions[0].name == "method"
        assert functions[0].class_name == "MyClass"
    
    def test_extract_multiple_functions(self, tmp_path):
        """Test extracting multiple functions."""
        test_file = tmp_path / "multi.py"
        test_file.write_text("""
def func1():
    pass

def func2():
    pass

class MyClass:
    def method(self):
        pass
""")
        
        tree = parse_file(test_file)
        functions = extract_functions(tree, test_file)
        
        assert len(functions) == 3
    
    def test_extract_async_function(self, tmp_path):
        """Test extracting an async function."""
        test_file = tmp_path / "async.py"
        test_file.write_text("async def hello():\n    pass\n")
        
        tree = parse_file(test_file)
        functions = extract_functions(tree, test_file)
        
        assert len(functions) == 1
        assert functions[0].name == "hello"


class TestGetSourceSegment:
    """Tests for source segment extraction."""
    
    def test_get_source_segment(self, tmp_path):
        """Test extracting source segment."""
        test_file = tmp_path / "source.py"
        test_file.write_text("line1\nline2\nline3\nline4\n")
        
        segment = get_source_segment(test_file, 2, 3)
        assert segment == "line2\nline3\n"
    
    def test_get_source_segment_single_line(self, tmp_path):
        """Test extracting single line."""
        test_file = tmp_path / "source.py"
        test_file.write_text("line1\nline2\nline3\n")
        
        segment = get_source_segment(test_file, 2, 2)
        assert segment == "line2\n"


class TestGetEndLine:
    """Tests for end line detection."""
    
    def test_get_end_line_with_end_lineno(self):
        """Test getting end line when end_lineno is available."""
        node = ast.parse("def f():\n    pass\n").body[0]
        end = get_end_line(node)
        assert end == 2
    
    def test_get_end_line_fallback(self):
        """Test fallback when end_lineno is not available."""
        node = ast.Name(id="x", ctx=ast.Load())
        node.lineno = 5
        end = get_end_line(node)
        assert end == 5


class TestParseRepository:
    """Tests for repository parsing."""
    
    def test_parse_repository(self, tmp_path):
        """Test parsing a repository."""
        test_file = tmp_path / "module.py"
        test_file.write_text("""
def function_a():
    x = 1
    y = 2
    return x + y

def function_b():
    a = 10
    b = 20
    return a * b
""")
        
        functions, errors = parse_repository(str(tmp_path), min_lines=1)
        
        assert len(functions) == 2
        assert len(errors) == 0
    
    def test_parse_repository_with_min_lines(self, tmp_path):
        """Test filtering by minimum lines."""
        test_file = tmp_path / "module.py"
        test_file.write_text("""
def short():
    pass

def longer():
    x = 1
    y = 2
    z = 3
    return x + y + z
""")
        
        functions, errors = parse_repository(str(tmp_path), min_lines=4)
        
        assert len(functions) == 1
        assert functions[0].name == "longer"
    
    def test_parse_repository_with_errors(self, tmp_path):
        """Test handling of parse errors."""
        (tmp_path / "valid.py").write_text("def valid(): pass")
        (tmp_path / "invalid.py").write_text("def broken( pass")
        
        functions, errors = parse_repository(str(tmp_path), min_lines=1)
        
        assert len(functions) == 1
        assert len(errors) == 1
