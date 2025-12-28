"""
Unit tests for the normalizer module.
"""

import ast
from collections import Counter

import pytest

from src.normalizer import (
    ASTNormalizer,
    NormalizedFunction,
    compute_complexity,
    compute_nesting_depths,
    compute_node_frequency,
    compute_token_shingles,
    count_function_arity,
    extract_control_flow_signature,
    has_return_value,
    normalize_function,
)


class TestASTNormalizer:
    """Tests for the ASTNormalizer class."""
    
    def test_normalize_variable_names(self):
        """Test that variable names are normalized."""
        code = "x = 1; y = 2; z = x + y"
        tree = ast.parse(code)
        
        normalizer = ASTNormalizer()
        normalized = normalizer.visit(tree)
        
        # Check that variables are renamed
        names = [n.id for n in ast.walk(normalized) if isinstance(n, ast.Name)]
        # Variables should be renamed to v1, v2, etc.
        assert all(n.startswith("v") or n in {"True", "False", "None"} for n in names)
    
    def test_normalize_constants(self):
        """Test that constants are normalized by type."""
        code = "x = 42"
        tree = ast.parse(code)
        
        normalizer = ASTNormalizer()
        normalized = normalizer.visit(tree)
        
        constants = [n.value for n in ast.walk(normalized) 
                     if isinstance(n, ast.Constant)]
        assert "INT" in constants
    
    def test_normalize_string_constants(self):
        """Test string constant normalization."""
        code = 'x = "hello world"'
        tree = ast.parse(code)
        
        normalizer = ASTNormalizer()
        normalized = normalizer.visit(tree)
        
        constants = [n.value for n in ast.walk(normalized) 
                     if isinstance(n, ast.Constant)]
        assert "STR" in constants
    
    def test_normalize_function_definition(self):
        """Test function definition normalization."""
        code = """
def my_function(arg1, arg2):
    result = arg1 + arg2
    return result
"""
        tree = ast.parse(code)
        func_node = tree.body[0]
        
        normalizer = ASTNormalizer()
        normalized = normalizer.visit(func_node)
        
        # Function name should be normalized
        assert normalized.name == "FUNC"
        # Parameters should be normalized
        param_names = [a.arg for a in normalized.args.args]
        assert all(p.startswith("p") for p in param_names)
    
    def test_normalize_async_function(self):
        """Test async function normalization."""
        code = "async def my_async(): pass"
        tree = ast.parse(code)
        func_node = tree.body[0]
        
        normalizer = ASTNormalizer()
        normalized = normalizer.visit(func_node)
        
        assert normalized.name == "ASYNC_FUNC"
    
    def test_strip_docstring(self):
        """Test that docstrings are stripped."""
        code = '''
def func():
    """This is a docstring."""
    pass
'''
        tree = ast.parse(code)
        func_node = tree.body[0]
        
        normalizer = ASTNormalizer()
        normalized = normalizer.visit(func_node)
        
        # Body should not contain the docstring
        assert len(normalized.body) == 1
        assert isinstance(normalized.body[0], ast.Pass)
    
    def test_normalize_attribute_access(self):
        """Test attribute access normalization."""
        code = "obj.attribute"
        tree = ast.parse(code, mode="eval")
        
        normalizer = ASTNormalizer()
        normalized = normalizer.visit(tree)
        
        attrs = [n.attr for n in ast.walk(normalized) 
                 if isinstance(n, ast.Attribute)]
        assert all(a == "ATTR" for a in attrs)
    
    def test_preserve_builtins(self):
        """Test that builtin names are preserved."""
        code = "x = len(list())"
        tree = ast.parse(code)
        
        normalizer = ASTNormalizer()
        normalized = normalizer.visit(tree)
        
        names = [n.id for n in ast.walk(normalized) 
                 if isinstance(n, ast.Name)]
        assert "len" in names
        assert "list" in names
    
    def test_normalize_imports(self):
        """Test import normalization."""
        code = "import os"
        tree = ast.parse(code)
        
        normalizer = ASTNormalizer()
        normalized = normalizer.visit(tree)
        
        imports = [n for n in ast.walk(normalized) if isinstance(n, ast.Import)]
        assert len(imports) == 1
        assert imports[0].names[0].name == "MODULE"
    
    def test_normalize_from_import(self):
        """Test from import normalization."""
        code = "from os import path"
        tree = ast.parse(code)
        
        normalizer = ASTNormalizer()
        normalized = normalizer.visit(tree)
        
        imports = [n for n in ast.walk(normalized) if isinstance(n, ast.ImportFrom)]
        assert len(imports) == 1
        assert imports[0].module == "MODULE"
    
    def test_reset(self):
        """Test normalizer reset functionality."""
        normalizer = ASTNormalizer()
        normalizer._get_var_placeholder("x")
        normalizer._get_var_placeholder("y")
        
        assert normalizer.var_counter == 2
        
        normalizer.reset()
        
        assert normalizer.var_counter == 0
        assert len(normalizer.var_mapping) == 0


class TestComputeNodeFrequency:
    """Tests for node frequency computation."""
    
    def test_simple_frequency(self):
        """Test node frequency for simple code."""
        code = "x = 1 + 2"
        tree = ast.parse(code)
        
        freq = compute_node_frequency(tree)
        
        assert freq["BinOp"] == 1
        assert freq["Constant"] >= 2
    
    def test_frequency_with_control_flow(self):
        """Test node frequency with control flow."""
        code = """
if x:
    y = 1
else:
    y = 2
"""
        tree = ast.parse(code)
        freq = compute_node_frequency(tree)
        
        assert freq["If"] == 1


class TestExtractControlFlowSignature:
    """Tests for control flow signature extraction."""
    
    def test_if_statement(self):
        """Test control flow signature for if statement."""
        code = """
def f():
    if x:
        pass
"""
        tree = ast.parse(code)
        sig = extract_control_flow_signature(tree)
        
        assert any("If" in s for s in sig)
    
    def test_for_loop(self):
        """Test control flow signature for for loop."""
        code = """
def f():
    for i in range(10):
        pass
"""
        tree = ast.parse(code)
        sig = extract_control_flow_signature(tree)
        
        assert any("For" in s for s in sig)
    
    def test_nested_control_flow(self):
        """Test control flow signature with nesting."""
        code = """
def f():
    for i in range(10):
        if i > 5:
            pass
"""
        tree = ast.parse(code)
        sig = extract_control_flow_signature(tree)
        
        # Should have both For and If at different depths
        assert any("For" in s for s in sig)
        assert any("If" in s for s in sig)
    
    def test_empty_function(self):
        """Test control flow signature for empty function."""
        code = "def f(): pass"
        tree = ast.parse(code)
        sig = extract_control_flow_signature(tree)
        
        assert any("FunctionDef" in s for s in sig)


class TestComputeNestingDepths:
    """Tests for nesting depth computation."""
    
    def test_flat_code(self):
        """Test nesting depths for flat code."""
        code = "x = 1"
        tree = ast.parse(code)
        depths = compute_nesting_depths(tree)
        
        assert len(depths) > 0
        assert depths[0] >= 1  # At least the module node
    
    def test_nested_code(self):
        """Test nesting depths for nested code."""
        code = """
def f():
    if x:
        for i in range(10):
            pass
"""
        tree = ast.parse(code)
        depths = compute_nesting_depths(tree)
        
        # Should have multiple depth levels
        assert len(depths) >= 4


class TestComputeComplexity:
    """Tests for complexity computation."""
    
    def test_simple_function(self):
        """Test complexity of simple function."""
        code = "def f(): pass"
        tree = ast.parse(code)
        complexity = compute_complexity(tree)
        
        assert complexity >= 1
    
    def test_if_adds_complexity(self):
        """Test that if statement adds complexity."""
        simple = "def f(): pass"
        with_if = "def f():\n    if x:\n        pass"
        
        simple_tree = ast.parse(simple)
        with_if_tree = ast.parse(with_if)
        
        assert compute_complexity(with_if_tree) > compute_complexity(simple_tree)
    
    def test_loop_adds_complexity(self):
        """Test that loops add complexity."""
        simple = "def f(): pass"
        with_loop = "def f():\n    for i in range(10):\n        pass"
        
        simple_tree = ast.parse(simple)
        with_loop_tree = ast.parse(with_loop)
        
        assert compute_complexity(with_loop_tree) > compute_complexity(simple_tree)
    
    def test_boolean_ops_add_complexity(self):
        """Test that boolean operations add complexity."""
        simple = "x = a"
        with_and = "x = a and b"
        
        simple_tree = ast.parse(simple)
        with_and_tree = ast.parse(with_and)
        
        assert compute_complexity(with_and_tree) > compute_complexity(simple_tree)


class TestComputeTokenShingles:
    """Tests for token shingle computation."""
    
    def test_shingles_created(self):
        """Test that shingles are created."""
        code = "x = 1 + 2 * 3"
        tree = ast.parse(code)
        shingles = compute_token_shingles(tree)
        
        assert len(shingles) > 0
    
    def test_different_code_different_shingles(self):
        """Test that different code produces different shingles."""
        code1 = "x = 1 + 2"
        code2 = "for i in range(10): pass"
        
        tree1 = ast.parse(code1)
        tree2 = ast.parse(code2)
        
        shingles1 = compute_token_shingles(tree1)
        shingles2 = compute_token_shingles(tree2)
        
        # Should not be identical
        assert shingles1 != shingles2
    
    def test_similar_code_overlapping_shingles(self):
        """Test that similar code has overlapping shingles."""
        code1 = "x = 1 + 2"
        code2 = "y = 3 + 4"  # Same structure, different values
        
        tree1 = ast.parse(code1)
        tree2 = ast.parse(code2)
        
        shingles1 = compute_token_shingles(tree1)
        shingles2 = compute_token_shingles(tree2)
        
        # Should have some overlap due to similar structure
        assert len(shingles1 & shingles2) > 0


class TestCountFunctionArity:
    """Tests for function arity counting."""
    
    def test_no_parameters(self):
        """Test arity of function with no parameters."""
        code = "def f(): pass"
        tree = ast.parse(code)
        func = tree.body[0]
        
        assert count_function_arity(func) == 0
    
    def test_positional_parameters(self):
        """Test arity with positional parameters."""
        code = "def f(a, b, c): pass"
        tree = ast.parse(code)
        func = tree.body[0]
        
        assert count_function_arity(func) == 3
    
    def test_with_args_kwargs(self):
        """Test arity with *args and **kwargs."""
        code = "def f(a, *args, **kwargs): pass"
        tree = ast.parse(code)
        func = tree.body[0]
        
        assert count_function_arity(func) == 3


class TestHasReturnValue:
    """Tests for return value detection."""
    
    def test_no_return(self):
        """Test function with no return."""
        code = "def f(): pass"
        tree = ast.parse(code)
        func = tree.body[0]
        
        assert not has_return_value(func)
    
    def test_return_none(self):
        """Test function with bare return."""
        code = "def f(): return"
        tree = ast.parse(code)
        func = tree.body[0]
        
        assert not has_return_value(func)
    
    def test_return_value(self):
        """Test function with return value."""
        code = "def f(): return 42"
        tree = ast.parse(code)
        func = tree.body[0]
        
        assert has_return_value(func)


class TestNormalizeFunction:
    """Tests for the complete normalization pipeline."""
    
    def test_normalize_simple_function(self):
        """Test normalizing a simple function."""
        code = """
def calculate(x, y):
    result = x + y
    return result
"""
        tree = ast.parse(code)
        func = tree.body[0]
        
        normalized = normalize_function(
            func, "calculate", "test.py", 1, 4
        )
        
        assert isinstance(normalized, NormalizedFunction)
        assert normalized.original_name == "calculate"
        assert normalized.arity == 2
        assert normalized.has_return
        assert not normalized.is_async
    
    def test_normalized_function_properties(self):
        """Test NormalizedFunction computed properties."""
        code = """
def func():
    x = 1
    y = 2
    return x + y
"""
        tree = ast.parse(code)
        func = tree.body[0]
        
        normalized = normalize_function(func, "func", "test.py", 1, 5)
        
        assert normalized.line_count == 5
        assert len(normalized.node_frequency) > 0
        assert len(normalized.token_shingles) > 0
    
    def test_normalized_function_complexity(self):
        """Test complexity score in normalized function."""
        code = """
def complex_func():
    for i in range(10):
        if i > 5:
            while True:
                break
"""
        tree = ast.parse(code)
        func = tree.body[0]
        
        normalized = normalize_function(func, "complex_func", "test.py", 1, 6)
        
        # Should have higher complexity due to nested control flow
        assert normalized.complexity_score > 1
