"""
Parser module for extracting functions and methods from Python source files.

This module handles:
- Recursive file discovery
- AST parsing with error handling
- Function and method extraction
"""

import ast
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Optional, Tuple


@dataclass
class FunctionInfo:
    """Represents a parsed function or method with its metadata."""
    
    name: str
    filepath: str
    start_line: int
    end_line: int
    ast_node: ast.FunctionDef
    class_name: Optional[str] = None
    source_code: str = ""
    
    @property
    def qualified_name(self) -> str:
        """Return fully qualified name including class if applicable."""
        if self.class_name:
            return f"{self.class_name}.{self.name}"
        return self.name
    
    @property
    def location(self) -> str:
        """Return formatted location string."""
        return f"{self.filepath}:{self.start_line}-{self.end_line}"
    
    @property
    def line_count(self) -> int:
        """Return number of lines in the function."""
        return self.end_line - self.start_line + 1


# Directories and patterns to exclude from scanning
EXCLUDED_DIRS = frozenset({
    '__pycache__',
    '.git',
    '.svn',
    '.hg',
    'node_modules',
    'venv',
    'env',
    '.venv',
    '.env',
    'virtualenv',
    'site-packages',
    'dist-packages',
    '.tox',
    '.nox',
    '.pytest_cache',
    '.mypy_cache',
    '.ruff_cache',
    'build',
    'dist',
    'eggs',
    '*.egg-info',
    '.eggs',
})

EXCLUDED_FILE_PATTERNS = frozenset({
    'setup.py',
    'conftest.py',
    '__init__.py',
})


def is_excluded_dir(dirname: str) -> bool:
    """Check if a directory should be excluded from scanning.

    Args:
        dirname: Name of the directory to check.

    Returns:
        True if the directory should be excluded, False otherwise.
    """
    return dirname in EXCLUDED_DIRS or dirname.startswith('.')


def is_excluded_file(filename: str) -> bool:
    """Check if a file should be excluded from scanning.

    Args:
        filename: Name of the file to check.

    Returns:
        True if the file should be excluded, False otherwise.
    """
    return filename in EXCLUDED_FILE_PATTERNS


def discover_python_files(root_path: str, include_tests: bool = False) -> Iterator[Path]:
    """Recursively discover Python files in a directory.

    Args:
        root_path: Root directory to scan.
        include_tests: Whether to include test files. Defaults to False.

    Yields:
        Path objects for each discovered Python file.

    Raises:
        FileNotFoundError: If the root_path does not exist.
    """
    root = Path(root_path)
    
    if not root.exists():
        raise FileNotFoundError(f"Path does not exist: {root_path}")
    
    if root.is_file():
        if root.suffix == '.py':
            yield root
        return
    
    for dirpath, dirnames, filenames in os.walk(root):
        # Filter out excluded directories (modifies in-place to skip them)
        dirnames[:] = [d for d in dirnames if not is_excluded_dir(d)]
        
        # Skip test directories unless explicitly included
        if not include_tests:
            dirnames[:] = [d for d in dirnames if d not in ('tests', 'test')]
        
        for filename in filenames:
            if not filename.endswith('.py'):
                continue
            if is_excluded_file(filename):
                continue
            if not include_tests and (filename.startswith('test_') or filename.endswith('_test.py')):
                continue
                
            yield Path(dirpath) / filename


def parse_file(filepath: Path) -> Optional[ast.Module]:
    """Parse a Python file into an AST.

    Args:
        filepath: Path to the Python file.

    Returns:
        AST module node, or None if parsing fails due to syntax errors
        or other exceptions.
    """
    try:
        with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
            source = f.read()
        return ast.parse(source, filename=str(filepath))
    except SyntaxError:
        return None
    except Exception:
        return None


def get_source_segment(filepath: Path, start_line: int, end_line: int) -> str:
    """Extract source code for a specific line range.

    Args:
        filepath: Path to the source file.
        start_line: Starting line number (1-indexed).
        end_line: Ending line number (1-indexed).

    Returns:
        Source code string for the specified range, or an empty string
        if extraction fails.
    """
    try:
        with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
            lines = f.readlines()
        return ''.join(lines[start_line - 1:end_line])
    except Exception:
        return ""


def get_end_line(node: ast.AST) -> int:
    """Get the end line number of an AST node.

    Args:
        node: AST node to get the end line for.

    Returns:
        End line number. If end_lineno is not available, walks the node
        to find the maximum line number.
    """
    if hasattr(node, 'end_lineno') and node.end_lineno is not None:
        return node.end_lineno
    
    # Fallback: walk the node to find the maximum line number
    max_line = getattr(node, 'lineno', 1)
    for child in ast.walk(node):
        if hasattr(child, 'lineno'):
            max_line = max(max_line, child.lineno)
        if hasattr(child, 'end_lineno') and child.end_lineno:
            max_line = max(max_line, child.end_lineno)
    return max_line


def extract_functions(tree: ast.Module, filepath: Path) -> List[FunctionInfo]:
    """Extract all functions and methods from an AST.

    Args:
        tree: AST module node to extract functions from.
        filepath: Path to the source file.

    Returns:
        List of FunctionInfo objects representing all functions and methods
        found in the AST.
    """
    functions: List[FunctionInfo] = []
    filepath_str = str(filepath)
    
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            class_name = node.name
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    start_line = item.lineno
                    end_line = get_end_line(item)
                    source = get_source_segment(filepath, start_line, end_line)
                    
                    functions.append(FunctionInfo(
                        name=item.name,
                        filepath=filepath_str,
                        start_line=start_line,
                        end_line=end_line,
                        ast_node=item,
                        class_name=class_name,
                        source_code=source,
                    ))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Check if this is a top-level function (not inside a class)
            # We do this by checking if the parent is the module
            parent_is_module = False
            for module_node in tree.body:
                if module_node is node:
                    parent_is_module = True
                    break
            
            if parent_is_module:
                start_line = node.lineno
                end_line = get_end_line(node)
                source = get_source_segment(filepath, start_line, end_line)
                
                functions.append(FunctionInfo(
                    name=node.name,
                    filepath=filepath_str,
                    start_line=start_line,
                    end_line=end_line,
                    ast_node=node,
                    class_name=None,
                    source_code=source,
                ))
    
    return functions


def parse_repository(
    root_path: str,
    min_lines: int = 3,
    include_tests: bool = False
) -> Tuple[List[FunctionInfo], List[str]]:
    """Parse all Python files in a repository and extract functions.

    Args:
        root_path: Root directory to scan.
        min_lines: Minimum number of lines for a function to be included.
            Defaults to 3.
        include_tests: Whether to include test files. Defaults to False.

    Returns:
        A tuple containing:
            - List of FunctionInfo objects for all extracted functions.
            - List of error messages for files that failed to parse.
    """
    functions: List[FunctionInfo] = []
    errors: List[str] = []
    
    for filepath in discover_python_files(root_path, include_tests):
        tree = parse_file(filepath)
        if tree is None:
            errors.append(f"Failed to parse: {filepath}")
            continue
        
        file_functions = extract_functions(tree, filepath)
        for func in file_functions:
            if func.line_count >= min_lines:
                functions.append(func)
    
    return functions, errors
