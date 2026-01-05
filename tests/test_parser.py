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
        """Test that qualified_name property includes class name when present.
        
        Creates a FunctionInfo with class_name set and verifies the
        qualified_name returns 'ClassName.method_name' format.
        """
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
        """Test that qualified_name returns just the function name when no class.
        
        Creates a FunctionInfo without class_name and verifies the
        qualified_name returns only the function name.
        """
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
        """Test that location property formats filepath and line range correctly.
        
        Verifies the location returns 'filepath:start_line-end_line' format.
        """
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
        """Test that line_count property calculates inclusive line count.
        
        Verifies that line_count returns end_line - start_line + 1.
        """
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
        """Test that common exclusion directories are recognized.
        
        Verifies directories like __pycache__, .git, venv, node_modules,
        and .venv are correctly identified as excluded.
        """
        assert is_excluded_dir("__pycache__")
        assert is_excluded_dir(".git")
        assert is_excluded_dir("venv")
        assert is_excluded_dir("node_modules")
        assert is_excluded_dir(".venv")
    
    def test_non_excluded_dirs(self):
        """Test that normal directories are not excluded.
        
        Verifies that standard source directories like src, lib, and utils
        are not flagged for exclusion.
        """
        assert not is_excluded_dir("src")
        assert not is_excluded_dir("lib")
        assert not is_excluded_dir("utils")
    
    def test_hidden_dirs_excluded(self):
        """Test that hidden directories are excluded.
        
        Verifies that directories starting with a dot are excluded.
        """
        assert is_excluded_dir(".hidden")
        assert is_excluded_dir(".config")
    
    def test_excluded_files(self):
        """Test that special files are excluded.
        
        Verifies that files like setup.py, conftest.py, and __init__.py
        are correctly identified for exclusion.
        """
        assert is_excluded_file("setup.py")
        assert is_excluded_file("conftest.py")
        assert is_excluded_file("__init__.py")
    
    def test_non_excluded_files(self):
        """Test that normal files are not excluded.
        
        Verifies that standard Python files like main.py and utils.py
        are not flagged for exclusion.
        """
        assert not is_excluded_file("main.py")
        assert not is_excluded_file("utils.py")


class TestDiscoverPythonFiles:
    """Tests for file discovery."""
    
    def test_discover_single_file(self, tmp_path):
        """Test discovering a single Python file.
        
        Args:
            tmp_path: Pytest fixture providing a temporary directory path.
        """
        test_file = tmp_path / "test.py"
        test_file.write_text("# test")
        
        files = list(discover_python_files(str(test_file)))
        assert len(files) == 1
        assert files[0] == test_file
    
    def test_discover_directory(self, tmp_path):
        """Test discovering Python files in a directory.
        
        Verifies that only .py files are discovered and non-Python files
        are ignored.
        
        Args:
            tmp_path: Pytest fixture providing a temporary directory path.
        """
        (tmp_path / "file1.py").write_text("# file1")
        (tmp_path / "file2.py").write_text("# file2")
        (tmp_path / "not_python.txt").write_text("text")
        
        files = list(discover_python_files(str(tmp_path)))
        assert len(files) == 2
        assert all(f.suffix == ".py" for f in files)
    
    def test_discover_recursive(self, tmp_path):
        """Test recursive directory scanning for Python files.
        
        Verifies that files in subdirectories are also discovered.
        
        Args:
            tmp_path: Pytest fixture providing a temporary directory path.
        """
        (tmp_path / "file1.py").write_text("# root")
        subdir = tmp_path / "subdir"
        subdir.mkdir()
        (subdir / "file2.py").write_text("# subdir")
        
        files = list(discover_python_files(str(tmp_path)))
        assert len(files) == 2
    
    def test_skip_excluded_dirs(self, tmp_path):
        """Test that excluded directories are skipped during discovery.
        
        Verifies that files inside __pycache__ and similar directories
        are not included in the discovered files.
        
        Args:
            tmp_path: Pytest fixture providing a temporary directory path.
        """
        (tmp_path / "file1.py").write_text("# good")
        pycache = tmp_path / "__pycache__"
        pycache.mkdir()
        (pycache / "cached.py").write_text("# cached")
        
        files = list(discover_python_files(str(tmp_path)))
        assert len(files) == 1
    
    def test_skip_test_files_by_default(self, tmp_path):
        """Test that test files are skipped by default.
        
        Verifies that files starting with 'test_' are excluded when
        include_tests is False (default).
        
        Args:
            tmp_path: Pytest fixture providing a temporary directory path.
        """
        (tmp_path / "main.py").write_text("# main")
        (tmp_path / "test_main.py").write_text("# test")
        
        files = list(discover_python_files(str(tmp_path)))
        assert len(files) == 1
    
    def test_include_test_files(self, tmp_path):
        """Test including test files when explicitly requested.
        
        Verifies that test files are included when include_tests=True.
        
        Args:
            tmp_path: Pytest fixture providing a temporary directory path.
        """
        (tmp_path / "main.py").write_text("# main")
        (tmp_path / "test_main.py").write_text("# test")
        
        files = list(discover_python_files(str(tmp_path), include_tests=True))
        assert len(files) == 2
    
    def test_nonexistent_path(self):
        """Test handling of nonexistent path.
        
        Verifies that FileNotFoundError is raised when path does not exist.
        """
        with pytest.raises(FileNotFoundError):
            list(discover_python_files("/nonexistent/path"))


class TestParseFile:
    """Tests for file parsing."""
    
    def test_parse_valid_file(self, tmp_path):
        """Test parsing a valid Python file returns an AST module.
        
        Args:
            tmp_path: Pytest fixture providing a temporary directory path.
        """
        test_file = tmp_path / "valid.py"
        test_file.write_text("def hello(): pass")
        
        tree = parse_file(test_file)
        assert tree is not None
        assert isinstance(tree, ast.Module)
    
    def test_parse_syntax_error(self, tmp_path):
        """Test handling of syntax errors returns None.
        
        Verifies that files with syntax errors return None instead of raising.
        
        Args:
            tmp_path: Pytest fixture providing a temporary directory path.
        """
        test_file = tmp_path / "invalid.py"
        test_file.write_text("def broken( pass")
        
        tree = parse_file(test_file)
        assert tree is None
    
    def test_parse_empty_file(self, tmp_path):
        """Test parsing an empty file returns a valid AST module.
        
        Args:
            tmp_path: Pytest fixture providing a temporary directory path.
        """
        test_file = tmp_path / "empty.py"
        test_file.write_text("")
        
        tree = parse_file(test_file)
        assert tree is not None


class TestExtractFunctions:
    """Tests for function extraction."""
    
    def test_extract_simple_function(self, tmp_path):
        """Test extracting a simple standalone function.
        
        Verifies that a top-level function is extracted with no class_name.
        
        Args:
            tmp_path: Pytest fixture providing a temporary directory path.
        """
        test_file = tmp_path / "simple.py"
        test_file.write_text("def hello():\n    print('hello')\n")
        
        tree = parse_file(test_file)
        functions = extract_functions(tree, test_file)
        
        assert len(functions) == 1
        assert functions[0].name == "hello"
        assert functions[0].class_name is None
    
    def test_extract_class_method(self, tmp_path):
        """Test extracting a method from a class.
        
        Verifies that class methods are extracted with the class_name set.
        
        Args:
            tmp_path: Pytest fixture providing a temporary directory path.
        """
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
        """Test extracting multiple functions from a single file.
        
        Verifies that all functions and methods are extracted correctly.
        
        Args:
            tmp_path: Pytest fixture providing a temporary directory path.
        """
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
        """Test extracting an async function.
        
        Verifies that async functions are extracted the same as regular functions.
        
        Args:
            tmp_path: Pytest fixture providing a temporary directory path.
        """
        test_file = tmp_path / "async.py"
        test_file.write_text("async def hello():\n    pass\n")
        
        tree = parse_file(test_file)
        functions = extract_functions(tree, test_file)
        
        assert len(functions) == 1
        assert functions[0].name == "hello"


class TestGetSourceSegment:
    """Tests for source segment extraction."""
    
    def test_get_source_segment(self, tmp_path):
        """Test extracting a multi-line source segment from a file.
        
        Args:
            tmp_path: Pytest fixture providing a temporary directory path.
        """
        test_file = tmp_path / "source.py"
        test_file.write_text("line1\nline2\nline3\nline4\n")
        
        segment = get_source_segment(test_file, 2, 3)
        assert segment == "line2\nline3\n"
    
    def test_get_source_segment_single_line(self, tmp_path):
        """Test extracting a single line source segment.
        
        Args:
            tmp_path: Pytest fixture providing a temporary directory path.
        """
        test_file = tmp_path / "source.py"
        test_file.write_text("line1\nline2\nline3\n")
        
        segment = get_source_segment(test_file, 2, 2)
        assert segment == "line2\n"


class TestGetEndLine:
    """Tests for end line detection."""
    
    def test_get_end_line_with_end_lineno(self):
        """Test getting end line when end_lineno attribute is available.
        
        Verifies that the end_lineno attribute is used when present on the node.
        """
        node = ast.parse("def f():\n    pass\n").body[0]
        end = get_end_line(node)
        assert end == 2
    
    def test_get_end_line_fallback(self):
        """Test fallback to lineno when end_lineno is not available.
        
        Verifies that lineno is used as fallback when end_lineno is missing.
        """
        node = ast.Name(id="x", ctx=ast.Load())
        node.lineno = 5
        end = get_end_line(node)
        assert end == 5


class TestParseRepository:
    """Tests for repository parsing."""
    
    def test_parse_repository(self, tmp_path):
        """Test parsing all functions in a repository directory.
        
        Verifies that all functions are extracted and no errors occur.
        
        Args:
            tmp_path: Pytest fixture providing a temporary directory path.
        """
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
        """Test filtering functions by minimum line count.
        
        Verifies that only functions meeting the min_lines threshold
        are included in the results.
        
        Args:
            tmp_path: Pytest fixture providing a temporary directory path.
        """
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
        """Test handling of parse errors in repository.
        
        Verifies that valid files are parsed while errors from invalid
        files are collected separately.
        
        Args:
            tmp_path: Pytest fixture providing a temporary directory path.
        """
        (tmp_path / "valid.py").write_text("def valid(): pass")
        (tmp_path / "invalid.py").write_text("def broken( pass")
        
        functions, errors = parse_repository(str(tmp_path), min_lines=1)
        
        assert len(functions) == 1
        assert len(errors) == 1
