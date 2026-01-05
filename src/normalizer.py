"""
Normalizer module for converting ASTs to canonical form.

This module handles:
- Variable name normalization
- Literal value normalization
- Structural canonicalization
- Feature extraction from normalized ASTs
"""

import ast
import hashlib
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclass
class NormalizedFunction:
    """Represents a normalized function with extracted features."""
    
    # Identification
    original_name: str
    qualified_name: str
    filepath: str
    start_line: int
    end_line: int
    
    # Normalized AST representation
    normalized_ast: ast.AST
    
    # Feature vectors
    node_frequency: Counter
    control_flow_signature: Tuple[str, ...]
    nesting_depths: List[int]
    complexity_score: int
    token_shingles: Set[int]
    
    # Additional metadata
    arity: int  # Number of parameters
    has_return: bool
    is_async: bool
    decorator_count: int
    
    @property
    def line_count(self) -> int:
        """Return number of lines in the function."""
        return self.end_line - self.start_line + 1


class ASTNormalizer(ast.NodeTransformer):
    """
    AST transformer that normalizes nodes to a canonical form.
    
    Normalization rules:
    - Variable names → v1, v2, v3, ...
    - Function parameters → p1, p2, p3, ...
    - Literal constants → type-based placeholders
    - Attribute access → ATTR
    - Function calls → preserve arity, normalize callee
    - Docstrings and comments → removed
    """
    
    def __init__(self):
        """Initialize the AST normalizer with empty state."""
        self.var_counter = 0
        self.param_counter = 0
        self.var_mapping: Dict[str, str] = {}
        self.param_mapping: Dict[str, str] = {}
        
    def reset(self) -> None:
        """Reset the normalizer state for a new function.
        
        Clears all variable and parameter mappings and resets counters to zero.
        Call this before normalizing a new function to ensure fresh state.
        """
        self.var_counter = 0
        self.param_counter = 0
        self.var_mapping = {}
        self.param_mapping = {}
    
    def _get_var_placeholder(self, name: str) -> str:
        """Get or create a placeholder for a variable name.
        
        Args:
            name: The original variable name.
            
        Returns:
            A normalized placeholder string (e.g., 'v1', 'v2').
        """
        if name not in self.var_mapping:
            self.var_counter += 1
            self.var_mapping[name] = f"v{self.var_counter}"
        return self.var_mapping[name]
    
    def _get_param_placeholder(self, name: str) -> str:
        """Get or create a placeholder for a parameter name.
        
        Args:
            name: The original parameter name.
            
        Returns:
            A normalized placeholder string (e.g., 'p1', 'p2').
        """
        if name not in self.param_mapping:
            self.param_counter += 1
            self.param_mapping[name] = f"p{self.param_counter}"
        return self.param_mapping[name]
    
    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        """Normalize function definition.
        
        Normalizes parameters, strips docstrings, removes decorators, and
        visits the function body.
        
        Args:
            node: The FunctionDef AST node to normalize.
            
        Returns:
            A normalized FunctionDef with generic name 'FUNC'.
        """
        # Normalize parameters first
        new_args = self._normalize_arguments(node.args)
        
        # Strip docstring if present
        new_body = list(node.body)
        if new_body and isinstance(new_body[0], ast.Expr):
            if isinstance(new_body[0].value, ast.Constant) and isinstance(new_body[0].value.value, str):
                new_body = new_body[1:]
        
        # Visit remaining body
        new_body = [self.visit(stmt) for stmt in new_body]
        new_body = [stmt for stmt in new_body if stmt is not None]
        
        return ast.FunctionDef(
            name="FUNC",
            args=new_args,
            body=new_body if new_body else [ast.Pass()],
            decorator_list=[],  # Strip decorators for comparison
            returns=None,
            type_comment=None,
        )
    
    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
        """Normalize async function definition.
        
        Normalizes parameters, strips docstrings, removes decorators, and
        visits the function body.
        
        Args:
            node: The AsyncFunctionDef AST node to normalize.
            
        Returns:
            A normalized AsyncFunctionDef with generic name 'ASYNC_FUNC'.
        """
        new_args = self._normalize_arguments(node.args)
        
        new_body = list(node.body)
        if new_body and isinstance(new_body[0], ast.Expr):
            if isinstance(new_body[0].value, ast.Constant) and isinstance(new_body[0].value.value, str):
                new_body = new_body[1:]
        
        new_body = [self.visit(stmt) for stmt in new_body]
        new_body = [stmt for stmt in new_body if stmt is not None]
        
        return ast.AsyncFunctionDef(
            name="ASYNC_FUNC",
            args=new_args,
            body=new_body if new_body else [ast.Pass()],
            decorator_list=[],
            returns=None,
            type_comment=None,
        )
    
    def _normalize_arguments(self, args: ast.arguments) -> ast.arguments:
        """Normalize function arguments.
        
        Replaces all argument names with placeholders and removes annotations
        and default values.
        
        Args:
            args: The arguments node from a function definition.
            
        Returns:
            A new arguments node with normalized parameter names.
        """
        def norm_arg(arg: ast.arg) -> ast.arg:
            name = self._get_param_placeholder(arg.arg)
            self.var_mapping[arg.arg] = name  # Also map as variable
            return ast.arg(arg=name, annotation=None, type_comment=None)
        
        return ast.arguments(
            posonlyargs=[norm_arg(a) for a in args.posonlyargs],
            args=[norm_arg(a) for a in args.args],
            vararg=norm_arg(args.vararg) if args.vararg else None,
            kwonlyargs=[norm_arg(a) for a in args.kwonlyargs],
            kw_defaults=[None] * len(args.kwonlyargs),
            kwarg=norm_arg(args.kwarg) if args.kwarg else None,
            defaults=[],
        )
    
    def visit_Name(self, node: ast.Name) -> ast.Name:
        """Normalize variable names.
        
        Replaces user-defined variable names with placeholders while preserving
        built-in names like 'self', 'cls', 'True', 'False', etc.
        
        Args:
            node: The Name AST node to normalize.
            
        Returns:
            A Name node with either the original built-in name or a placeholder.
        """
        # Keep built-in names
        builtins = {'True', 'False', 'None', 'print', 'len', 'range', 'str', 'int', 
                    'float', 'list', 'dict', 'set', 'tuple', 'bool', 'type', 'isinstance',
                    'hasattr', 'getattr', 'setattr', 'super', 'self', 'cls'}
        if node.id in builtins:
            return node
        
        new_name = self._get_var_placeholder(node.id)
        return ast.Name(id=new_name, ctx=node.ctx)
    
    def visit_Constant(self, node: ast.Constant) -> ast.Constant:
        """Normalize literal constants to type-based placeholders.
        
        Replaces actual constant values with type indicators (e.g., 'INT',
        'STR', 'FLOAT') to allow matching functions with different literal
        values but same structure.
        
        Args:
            node: The Constant AST node to normalize.
            
        Returns:
            A Constant node with a type-based placeholder value.
        """
        value = node.value
        if isinstance(value, bool):
            return ast.Constant(value="BOOL")
        elif isinstance(value, int):
            return ast.Constant(value="INT")
        elif isinstance(value, float):
            return ast.Constant(value="FLOAT")
        elif isinstance(value, str):
            return ast.Constant(value="STR")
        elif isinstance(value, bytes):
            return ast.Constant(value="BYTES")
        elif value is None:
            return node
        else:
            return ast.Constant(value="CONST")
    
    def visit_Attribute(self, node: ast.Attribute) -> ast.Attribute:
        """Normalize attribute access.
        
        Replaces attribute names with 'ATTR' placeholder while preserving
        the structure of the attribute access.
        
        Args:
            node: The Attribute AST node to normalize.
            
        Returns:
            An Attribute node with the attribute name replaced by 'ATTR'.
        """
        new_value = self.visit(node.value)
        return ast.Attribute(value=new_value, attr="ATTR", ctx=node.ctx)
    
    def visit_Call(self, node: ast.Call) -> ast.Call:
        """Normalize function calls.
        
        Preserves the arity (number of arguments) and normalizes the callee
        and all arguments.
        
        Args:
            node: The Call AST node to normalize.
            
        Returns:
            A Call node with normalized callee and arguments.
        """
        new_func = self.visit(node.func)
        new_args = [self.visit(arg) for arg in node.args]
        new_keywords = [
            ast.keyword(arg=None, value=self.visit(kw.value))
            for kw in node.keywords
        ]
        return ast.Call(func=new_func, args=new_args, keywords=new_keywords)
    
    def visit_Expr(self, node: ast.Expr) -> Optional[ast.Expr]:
        """Handle expression statements.
        
        Filters out standalone string literals which are typically docstrings
        or inline comments.
        
        Args:
            node: The Expr AST node to normalize.
            
        Returns:
            A normalized Expr node, or None if it's a string literal.
        """
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return None  # Remove docstrings and string comments
        new_value = self.visit(node.value)
        return ast.Expr(value=new_value)
    
    def visit_Import(self, node: ast.Import) -> ast.Import:
        """Normalize import statements.
        
        Replaces all imported module names with 'MODULE' placeholder.
        
        Args:
            node: The Import AST node to normalize.
            
        Returns:
            An Import node with generic 'MODULE' name.
        """
        return ast.Import(names=[ast.alias(name="MODULE", asname=None)])
    
    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.ImportFrom:
        """Normalize from-import statements.
        
        Replaces module and imported names with generic placeholders.
        
        Args:
            node: The ImportFrom AST node to normalize.
            
        Returns:
            An ImportFrom node with 'MODULE' and 'IMPORT' placeholders.
        """
        return ast.ImportFrom(
            module="MODULE",
            names=[ast.alias(name="IMPORT", asname=None)],
            level=0
        )
    
    def generic_visit(self, node: ast.AST) -> ast.AST:
        """Default visitor that recursively visits child nodes.
        
        Handles any AST node type not covered by specific visit_* methods.
        Recursively normalizes all child nodes.
        
        Args:
            node: Any AST node to process.
            
        Returns:
            The node with all children recursively normalized.
        """
        for field, old_value in ast.iter_fields(node):
            if isinstance(old_value, list):
                new_values = []
                for value in old_value:
                    if isinstance(value, ast.AST):
                        value = self.visit(value)
                        if value is not None:
                            new_values.append(value)
                    else:
                        new_values.append(value)
                setattr(node, field, new_values)
            elif isinstance(old_value, ast.AST):
                new_node = self.visit(old_value)
                if new_node is None:
                    delattr(node, field)
                else:
                    setattr(node, field, new_node)
        return node


def compute_node_frequency(node: ast.AST) -> Counter:
    """
    Compute frequency of each node type in an AST.
    
    Args:
        node: Root AST node
        
    Returns:
        Counter mapping node type names to frequencies
    """
    counter: Counter = Counter()
    for child in ast.walk(node):
        counter[type(child).__name__] += 1
    return counter


def extract_control_flow_signature(node: ast.AST) -> Tuple[str, ...]:
    """
    Extract a sequence of control flow node types.
    
    This captures the structural "shape" of the function's control flow.
    
    Args:
        node: Root AST node
        
    Returns:
        Tuple of control flow node type names in order
    """
    control_flow_types = (
        ast.If, ast.For, ast.While, ast.Try, ast.With,
        ast.Return, ast.Raise, ast.Break, ast.Continue,
        ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
        ast.Match,  # Python 3.10+
    )
    
    signature = []
    
    def visit(n: ast.AST, depth: int = 0):
        if isinstance(n, control_flow_types):
            signature.append(f"{type(n).__name__}@{depth}")
        
        for child in ast.iter_child_nodes(n):
            child_depth = depth + 1 if isinstance(n, control_flow_types) else depth
            visit(child, child_depth)
    
    visit(node)
    return tuple(signature)


def compute_nesting_depths(node: ast.AST) -> List[int]:
    """
    Compute histogram of nesting depths in the AST.
    
    Args:
        node: Root AST node
        
    Returns:
        List where index i is count of nodes at depth i
    """
    depths: List[int] = []
    
    def visit(n: ast.AST, depth: int = 0):
        while len(depths) <= depth:
            depths.append(0)
        depths[depth] += 1
        
        for child in ast.iter_child_nodes(n):
            visit(child, depth + 1)
    
    visit(node)
    return depths


def compute_complexity(node: ast.AST) -> int:
    """
    Compute a cyclomatic-like complexity score.
    
    This counts decision points and structural complexity.
    
    Args:
        node: Root AST node
        
    Returns:
        Integer complexity score
    """
    complexity = 1  # Base complexity
    
    for child in ast.walk(node):
        if isinstance(child, (ast.If, ast.While, ast.For)):
            complexity += 1
        elif isinstance(child, ast.Try):
            complexity += len(child.handlers) + (1 if child.orelse else 0)
        elif isinstance(child, (ast.And, ast.Or)):
            complexity += 1
        elif isinstance(child, ast.comprehension):
            complexity += 1 + len(child.ifs)
    
    return complexity


def compute_token_shingles(node: ast.AST, shingle_size: int = 3) -> Set[int]:
    """
    Compute hash values of token shingles from AST walk.
    
    This creates a set of hashed n-grams from the AST traversal,
    useful for quick similarity estimation.
    
    Args:
        node: Root AST node
        shingle_size: Size of each shingle (n-gram)
        
    Returns:
        Set of hash values for shingles
    """
    # Extract token sequence from AST
    tokens: List[str] = []
    
    for child in ast.walk(node):
        token = type(child).__name__
        
        # Add additional context for some node types
        if isinstance(child, ast.BinOp):
            token = f"BinOp_{type(child.op).__name__}"
        elif isinstance(child, ast.UnaryOp):
            token = f"UnaryOp_{type(child.op).__name__}"
        elif isinstance(child, ast.Compare):
            ops = "_".join(type(op).__name__ for op in child.ops)
            token = f"Compare_{ops}"
        elif isinstance(child, ast.BoolOp):
            token = f"BoolOp_{type(child.op).__name__}"
        
        tokens.append(token)
    
    # Create shingles
    shingles: Set[int] = set()
    for i in range(len(tokens) - shingle_size + 1):
        shingle = tuple(tokens[i:i + shingle_size])
        shingle_hash = hash(shingle)
        shingles.add(shingle_hash)
    
    return shingles


def count_function_arity(node: ast.FunctionDef) -> int:
    """Count the number of parameters in a function.
    
    Includes positional-only, regular, keyword-only, *args, and **kwargs
    in the count.
    
    Args:
        node: A FunctionDef or AsyncFunctionDef AST node.
        
    Returns:
        Total number of parameters in the function signature.
    """
    args = node.args
    count = (
        len(args.posonlyargs) +
        len(args.args) +
        len(args.kwonlyargs) +
        (1 if args.vararg else 0) +
        (1 if args.kwarg else 0)
    )
    return count


def has_return_value(node: ast.FunctionDef) -> bool:
    """Check if the function has any return statements with values.
    
    Walks the entire function body looking for return statements that
    return a value (not bare returns).
    
    Args:
        node: A FunctionDef or AsyncFunctionDef AST node.
        
    Returns:
        True if the function contains at least one return with a value.
    """
    for child in ast.walk(node):
        if isinstance(child, ast.Return) and child.value is not None:
            return True
    return False


def normalize_function(func_node: ast.FunctionDef, qualified_name: str,
                       filepath: str, start_line: int, end_line: int) -> NormalizedFunction:
    """
    Normalize a function AST and extract all features.
    
    Args:
        func_node: The function's AST node
        qualified_name: Full name including class if applicable
        filepath: Path to the source file
        start_line: Starting line number
        end_line: Ending line number
        
    Returns:
        NormalizedFunction with all features extracted
    """
    # Create normalized AST
    normalizer = ASTNormalizer()
    normalizer.reset()
    
    # Copy the node to avoid modifying original
    import copy
    node_copy = copy.deepcopy(func_node)
    normalized_ast = normalizer.visit(node_copy)
    
    # Extract features from normalized AST
    node_frequency = compute_node_frequency(normalized_ast)
    control_flow_signature = extract_control_flow_signature(normalized_ast)
    nesting_depths = compute_nesting_depths(normalized_ast)
    complexity_score = compute_complexity(normalized_ast)
    token_shingles = compute_token_shingles(normalized_ast)
    
    return NormalizedFunction(
        original_name=func_node.name,
        qualified_name=qualified_name,
        filepath=filepath,
        start_line=start_line,
        end_line=end_line,
        normalized_ast=normalized_ast,
        node_frequency=node_frequency,
        control_flow_signature=control_flow_signature,
        nesting_depths=nesting_depths,
        complexity_score=complexity_score,
        token_shingles=token_shingles,
        arity=count_function_arity(func_node),
        has_return=has_return_value(func_node),
        is_async=isinstance(func_node, ast.AsyncFunctionDef),
        decorator_count=len(func_node.decorator_list),
    )
