"""
Similarity module for computing similarity scores between functions.

This module implements:
- Jaccard similarity over node-type sets
- Cosine similarity over node frequency vectors
- Sequence similarity over control-flow signatures
- Combined weighted similarity scoring
- Clustering of similar functions
"""

import math
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import combinations
from typing import Dict, List, Optional, Set, Tuple

from .normalizer import NormalizedFunction


@dataclass
class SimilarityResult:
    """Result of comparing two functions."""
    
    func1: NormalizedFunction
    func2: NormalizedFunction
    
    # Individual similarity scores (0.0 to 1.0)
    jaccard_similarity: float
    cosine_similarity: float
    control_flow_similarity: float
    shingle_similarity: float
    
    # Combined weighted score
    combined_score: float
    
    # Structural explanation
    explanation: str
    
    def __lt__(self, other: 'SimilarityResult') -> bool:
        """Allow sorting by combined score.
        
        Args:
            other: Another SimilarityResult to compare against.
            
        Returns:
            True if this result's combined score is less than the other's.
        """
        return self.combined_score < other.combined_score


@dataclass
class CloneCluster:
    """A group of functions that are semantic clones of each other."""
    
    functions: List[NormalizedFunction]
    avg_similarity: float
    explanation: str
    
    @property
    def size(self) -> int:
        """Get the number of functions in the cluster.
        
        Returns:
            The count of functions in this cluster.
        """
        return len(self.functions)


def jaccard_similarity(set1: Set, set2: Set) -> float:
    """
    Compute Jaccard similarity between two sets.
    
    Jaccard = |A ∩ B| / |A ∪ B|
    
    Args:
        set1: First set
        set2: Second set
        
    Returns:
        Similarity score between 0.0 and 1.0
    """
    if not set1 and not set2:
        return 1.0
    
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    
    return intersection / union if union > 0 else 0.0


def cosine_similarity(counter1: Counter, counter2: Counter) -> float:
    """
    Compute cosine similarity between two frequency vectors.
    
    Cosine = (A · B) / (|A| × |B|)
    
    Args:
        counter1: First frequency counter
        counter2: Second frequency counter
        
    Returns:
        Similarity score between 0.0 and 1.0
    """
    # Get all keys
    all_keys = set(counter1.keys()) | set(counter2.keys())
    
    if not all_keys:
        return 1.0
    
    # Compute dot product
    dot_product = sum(counter1.get(k, 0) * counter2.get(k, 0) for k in all_keys)
    
    # Compute magnitudes
    mag1 = math.sqrt(sum(v ** 2 for v in counter1.values()))
    mag2 = math.sqrt(sum(v ** 2 for v in counter2.values()))
    
    if mag1 == 0 or mag2 == 0:
        return 0.0
    
    return dot_product / (mag1 * mag2)


def sequence_similarity(seq1: Tuple[str, ...], seq2: Tuple[str, ...]) -> float:
    """
    Compute similarity between two sequences using SequenceMatcher.
    
    Args:
        seq1: First sequence
        seq2: Second sequence
        
    Returns:
        Similarity score between 0.0 and 1.0
    """
    if not seq1 and not seq2:
        return 1.0
    if not seq1 or not seq2:
        return 0.0
    
    return SequenceMatcher(None, seq1, seq2).ratio()


def shingle_similarity(shingles1: Set[int], shingles2: Set[int]) -> float:
    """
    Compute Jaccard similarity between two sets of shingle hashes.
    
    Args:
        shingles1: First set of shingle hashes
        shingles2: Second set of shingle hashes
        
    Returns:
        Similarity score between 0.0 and 1.0
    """
    return jaccard_similarity(shingles1, shingles2)


def complexity_similarity(complexity1: int, complexity2: int) -> float:
    """
    Compute similarity based on complexity scores.
    
    Args:
        complexity1: First complexity score
        complexity2: Second complexity score
        
    Returns:
        Similarity score between 0.0 and 1.0
    """
    if complexity1 == 0 and complexity2 == 0:
        return 1.0
    
    max_complexity = max(complexity1, complexity2)
    diff = abs(complexity1 - complexity2)
    
    return 1.0 - (diff / max_complexity) if max_complexity > 0 else 1.0


def nesting_similarity(depths1: List[int], depths2: List[int]) -> float:
    """
    Compute similarity between nesting depth histograms.
    
    Args:
        depths1: First depth histogram
        depths2: Second depth histogram
        
    Returns:
        Similarity score between 0.0 and 1.0
    """
    # Pad to same length
    max_len = max(len(depths1), len(depths2))
    d1 = depths1 + [0] * (max_len - len(depths1))
    d2 = depths2 + [0] * (max_len - len(depths2))
    
    # Convert to counters for cosine similarity
    counter1 = Counter({i: v for i, v in enumerate(d1)})
    counter2 = Counter({i: v for i, v in enumerate(d2)})
    
    return cosine_similarity(counter1, counter2)


def generate_explanation(func1: NormalizedFunction, func2: NormalizedFunction,
                        jaccard: float, cosine: float, 
                        cf_sim: float, shingle: float) -> str:
    """
    Generate a human-readable explanation of why two functions are similar.
    
    Args:
        func1: First normalized function
        func2: Second normalized function
        jaccard: Jaccard similarity score
        cosine: Cosine similarity score
        cf_sim: Control flow similarity score
        shingle: Shingle similarity score
        
    Returns:
        Explanation string
    """
    explanations = []
    
    # Control flow similarity
    if cf_sim > 0.9:
        explanations.append("Nearly identical control flow structure")
    elif cf_sim > 0.7:
        explanations.append("Similar control flow patterns")
    
    # Node frequency similarity
    if cosine > 0.9:
        explanations.append("Very similar AST composition")
    elif cosine > 0.7:
        explanations.append("Similar AST node distribution")
    
    # Structural similarity
    if jaccard > 0.8:
        explanations.append("Overlapping structural elements")
    
    # Complexity match
    if func1.complexity_score == func2.complexity_score:
        explanations.append(f"Same complexity ({func1.complexity_score})")
    elif abs(func1.complexity_score - func2.complexity_score) <= 2:
        explanations.append("Similar complexity levels")
    
    # Arity match
    if func1.arity == func2.arity:
        explanations.append(f"Same parameter count ({func1.arity})")
    
    # Return behavior
    if func1.has_return == func2.has_return:
        if func1.has_return:
            explanations.append("Both return values")
        else:
            explanations.append("Both are void functions")
    
    if not explanations:
        explanations.append("General structural similarity")
    
    return "; ".join(explanations)


def compute_similarity(
    func1: NormalizedFunction,
    func2: NormalizedFunction,
    weights: Optional[Dict[str, float]] = None
) -> SimilarityResult:
    """
    Compute comprehensive similarity between two normalized functions.
    
    Args:
        func1: First normalized function
        func2: Second normalized function
        weights: Optional custom weights for combining scores
        
    Returns:
        SimilarityResult with all metrics and combined score
    """
    # Default weights for combining metrics
    if weights is None:
        weights = {
            'jaccard': 0.15,
            'cosine': 0.30,
            'control_flow': 0.30,
            'shingle': 0.25,
        }
    
    # Compute individual similarities
    jaccard = jaccard_similarity(
        set(func1.node_frequency.keys()),
        set(func2.node_frequency.keys())
    )
    
    cosine = cosine_similarity(func1.node_frequency, func2.node_frequency)
    
    cf_sim = sequence_similarity(
        func1.control_flow_signature,
        func2.control_flow_signature
    )
    
    shingle = shingle_similarity(func1.token_shingles, func2.token_shingles)
    
    # Compute weighted combined score
    combined = (
        weights['jaccard'] * jaccard +
        weights['cosine'] * cosine +
        weights['control_flow'] * cf_sim +
        weights['shingle'] * shingle
    )
    
    # Generate explanation
    explanation = generate_explanation(func1, func2, jaccard, cosine, cf_sim, shingle)
    
    return SimilarityResult(
        func1=func1,
        func2=func2,
        jaccard_similarity=jaccard,
        cosine_similarity=cosine,
        control_flow_similarity=cf_sim,
        shingle_similarity=shingle,
        combined_score=combined,
        explanation=explanation,
    )


def quick_filter(func1: NormalizedFunction, func2: NormalizedFunction,
                 threshold: float = 0.5) -> bool:
    """
    Quick filter to avoid expensive comparisons for clearly dissimilar functions.
    
    This uses cheap heuristics to prune obviously non-matching pairs.
    
    Args:
        func1: First function
        func2: Second function
        threshold: Minimum similarity threshold for final comparison
        
    Returns:
        True if the pair should be fully compared, False to skip
    """
    # Skip if complexity difference is too large
    complexity_diff = abs(func1.complexity_score - func2.complexity_score)
    max_complexity = max(func1.complexity_score, func2.complexity_score)
    if max_complexity > 0 and complexity_diff / max_complexity > 0.5:
        return False
    
    # Skip if line count difference is too large
    lines1 = func1.line_count
    lines2 = func2.line_count
    max_lines = max(lines1, lines2)
    if max_lines > 0 and abs(lines1 - lines2) / max_lines > 0.5:
        return False
    
    # Skip if control flow signatures are completely different
    if func1.control_flow_signature and func2.control_flow_signature:
        cf_overlap = set(func1.control_flow_signature) & set(func2.control_flow_signature)
        cf_total = set(func1.control_flow_signature) | set(func2.control_flow_signature)
        if cf_total and len(cf_overlap) / len(cf_total) < 0.3:
            return False
    
    # Quick shingle check - if very few shingles match, skip
    if func1.token_shingles and func2.token_shingles:
        shingle_overlap = len(func1.token_shingles & func2.token_shingles)
        min_shingles = min(len(func1.token_shingles), len(func2.token_shingles))
        if min_shingles > 0 and shingle_overlap / min_shingles < 0.2:
            return False
    
    return True


def find_similar_pairs(
    functions: List[NormalizedFunction],
    threshold: float = 0.85,
    use_quick_filter: bool = True
) -> List[SimilarityResult]:
    """
    Find all pairs of functions with similarity above threshold.
    
    Args:
        functions: List of normalized functions to compare
        threshold: Minimum similarity score to report
        use_quick_filter: Whether to use quick filtering heuristics
        
    Returns:
        List of SimilarityResult for pairs above threshold
    """
    results: List[SimilarityResult] = []
    comparisons_made = 0
    comparisons_skipped = 0
    
    for func1, func2 in combinations(functions, 2):
        # Skip comparing functions in same file with same name (duplicates from nested classes, etc.)
        if func1.filepath == func2.filepath and func1.qualified_name == func2.qualified_name:
            continue
        
        # Apply quick filter
        if use_quick_filter and not quick_filter(func1, func2, threshold):
            comparisons_skipped += 1
            continue
        
        comparisons_made += 1
        result = compute_similarity(func1, func2)
        
        if result.combined_score >= threshold:
            results.append(result)
    
    # Sort by similarity (highest first)
    results.sort(reverse=True)
    
    return results


def cluster_clones(
    similarity_results: List[SimilarityResult],
    threshold: float = 0.85
) -> List[CloneCluster]:
    """
    Group similar functions into clusters.
    
    Uses a simple union-find approach to group functions that are
    mutually similar.
    
    Args:
        similarity_results: List of similarity results from find_similar_pairs
        threshold: Minimum similarity to be in same cluster
        
    Returns:
        List of CloneCluster objects
    """
    # Build adjacency information
    func_to_cluster: Dict[str, int] = {}
    clusters: List[Set[str]] = []
    func_lookup: Dict[str, NormalizedFunction] = {}
    
    def get_func_key(func: NormalizedFunction) -> str:
        return f"{func.filepath}:{func.start_line}:{func.qualified_name}"
    
    for result in similarity_results:
        if result.combined_score < threshold:
            continue
        
        key1 = get_func_key(result.func1)
        key2 = get_func_key(result.func2)
        
        func_lookup[key1] = result.func1
        func_lookup[key2] = result.func2
        
        cluster1 = func_to_cluster.get(key1)
        cluster2 = func_to_cluster.get(key2)
        
        if cluster1 is None and cluster2 is None:
            # Create new cluster
            new_cluster_idx = len(clusters)
            clusters.append({key1, key2})
            func_to_cluster[key1] = new_cluster_idx
            func_to_cluster[key2] = new_cluster_idx
        elif cluster1 is None:
            # Add func1 to func2's cluster
            clusters[cluster2].add(key1)
            func_to_cluster[key1] = cluster2
        elif cluster2 is None:
            # Add func2 to func1's cluster
            clusters[cluster1].add(key2)
            func_to_cluster[key2] = cluster1
        elif cluster1 != cluster2:
            # Merge clusters
            clusters[cluster1].update(clusters[cluster2])
            for key in clusters[cluster2]:
                func_to_cluster[key] = cluster1
            clusters[cluster2] = set()  # Empty the merged cluster
    
    # Convert to CloneCluster objects
    result_clusters: List[CloneCluster] = []
    
    for cluster_keys in clusters:
        if len(cluster_keys) < 2:
            continue
        
        cluster_funcs = [func_lookup[key] for key in cluster_keys]
        
        # Compute average similarity within cluster
        total_sim = 0.0
        count = 0
        for result in similarity_results:
            key1 = get_func_key(result.func1)
            key2 = get_func_key(result.func2)
            if key1 in cluster_keys and key2 in cluster_keys:
                total_sim += result.combined_score
                count += 1
        
        avg_sim = total_sim / count if count > 0 else 0.0
        
        # Generate cluster explanation
        explanation = f"Cluster of {len(cluster_funcs)} similar functions"
        
        result_clusters.append(CloneCluster(
            functions=cluster_funcs,
            avg_similarity=avg_sim,
            explanation=explanation,
        ))
    
    # Sort by cluster size (largest first)
    result_clusters.sort(key=lambda c: (c.size, c.avg_similarity), reverse=True)
    
    return result_clusters
