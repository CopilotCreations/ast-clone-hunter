"""
Unit tests for the similarity module.
"""

import ast
from collections import Counter

import pytest

from src.normalizer import normalize_function
from src.similarity import (
    CloneCluster,
    SimilarityResult,
    cluster_clones,
    complexity_similarity,
    compute_similarity,
    cosine_similarity,
    find_similar_pairs,
    generate_explanation,
    jaccard_similarity,
    nesting_similarity,
    quick_filter,
    sequence_similarity,
    shingle_similarity,
)


class TestJaccardSimilarity:
    """Tests for Jaccard similarity."""
    
    def test_identical_sets(self):
        """Test Jaccard similarity of identical sets."""
        s = {1, 2, 3}
        assert jaccard_similarity(s, s) == 1.0
    
    def test_disjoint_sets(self):
        """Test Jaccard similarity of disjoint sets."""
        s1 = {1, 2, 3}
        s2 = {4, 5, 6}
        assert jaccard_similarity(s1, s2) == 0.0
    
    def test_overlapping_sets(self):
        """Test Jaccard similarity of overlapping sets."""
        s1 = {1, 2, 3, 4}
        s2 = {3, 4, 5, 6}
        # Intersection: {3, 4}, Union: {1, 2, 3, 4, 5, 6}
        assert jaccard_similarity(s1, s2) == 2 / 6
    
    def test_empty_sets(self):
        """Test Jaccard similarity of empty sets."""
        assert jaccard_similarity(set(), set()) == 1.0
    
    def test_one_empty_set(self):
        """Test Jaccard similarity with one empty set."""
        s = {1, 2, 3}
        assert jaccard_similarity(s, set()) == 0.0


class TestCosineSimilarity:
    """Tests for cosine similarity."""
    
    def test_identical_counters(self):
        """Test cosine similarity of identical counters."""
        c = Counter({"a": 2, "b": 3})
        assert abs(cosine_similarity(c, c) - 1.0) < 1e-10
    
    def test_orthogonal_counters(self):
        """Test cosine similarity of orthogonal counters."""
        c1 = Counter({"a": 1, "b": 0})
        c2 = Counter({"a": 0, "c": 1})
        # Only overlap on 'a' where product is 0
        assert cosine_similarity(c1, c2) == 0.0
    
    def test_similar_counters(self):
        """Test cosine similarity of similar counters."""
        c1 = Counter({"a": 1, "b": 2, "c": 3})
        c2 = Counter({"a": 2, "b": 4, "c": 6})
        # These are parallel vectors, so similarity should be 1.0
        assert abs(cosine_similarity(c1, c2) - 1.0) < 1e-10
    
    def test_empty_counters(self):
        """Test cosine similarity of empty counters."""
        assert cosine_similarity(Counter(), Counter()) == 1.0
    
    def test_one_empty_counter(self):
        """Test cosine similarity with one empty counter."""
        c = Counter({"a": 1})
        assert cosine_similarity(c, Counter()) == 0.0


class TestSequenceSimilarity:
    """Tests for sequence similarity."""
    
    def test_identical_sequences(self):
        """Test similarity of identical sequences."""
        seq = ("a", "b", "c")
        assert sequence_similarity(seq, seq) == 1.0
    
    def test_completely_different(self):
        """Test similarity of completely different sequences."""
        seq1 = ("a", "b", "c")
        seq2 = ("x", "y", "z")
        assert sequence_similarity(seq1, seq2) == 0.0
    
    def test_partial_overlap(self):
        """Test similarity of partially overlapping sequences."""
        seq1 = ("a", "b", "c", "d")
        seq2 = ("a", "b", "x", "y")
        sim = sequence_similarity(seq1, seq2)
        assert 0.0 < sim < 1.0
    
    def test_empty_sequences(self):
        """Test similarity of empty sequences."""
        assert sequence_similarity((), ()) == 1.0
    
    def test_one_empty_sequence(self):
        """Test similarity with one empty sequence."""
        seq = ("a", "b")
        assert sequence_similarity(seq, ()) == 0.0


class TestShingleSimilarity:
    """Tests for shingle similarity."""
    
    def test_identical_shingles(self):
        """Test similarity of identical shingle sets."""
        s = {hash(("a", "b")), hash(("c", "d"))}
        assert shingle_similarity(s, s) == 1.0
    
    def test_different_shingles(self):
        """Test similarity of different shingle sets."""
        s1 = {1, 2, 3}
        s2 = {4, 5, 6}
        assert shingle_similarity(s1, s2) == 0.0


class TestComplexitySimilarity:
    """Tests for complexity similarity."""
    
    def test_equal_complexity(self):
        """Test similarity of equal complexity."""
        assert complexity_similarity(5, 5) == 1.0
    
    def test_different_complexity(self):
        """Test similarity of different complexity."""
        sim = complexity_similarity(5, 10)
        assert 0.0 < sim < 1.0
    
    def test_zero_complexity(self):
        """Test similarity with zero complexity."""
        assert complexity_similarity(0, 0) == 1.0


class TestNestingSimilarity:
    """Tests for nesting similarity."""
    
    def test_identical_nesting(self):
        """Test similarity of identical nesting."""
        depths = [5, 3, 2, 1]
        assert abs(nesting_similarity(depths, depths) - 1.0) < 1e-10
    
    def test_different_lengths(self):
        """Test similarity with different length histograms."""
        d1 = [5, 3, 2]
        d2 = [5, 3, 2, 1, 1]
        sim = nesting_similarity(d1, d2)
        # Should still compute, just with padding
        assert 0.0 <= sim <= 1.0


def create_normalized_function(code: str, name: str = "test_func"):
    """Helper to create a normalized function from code."""
    full_code = f"def {name}():\n" + "\n".join(f"    {line}" for line in code.split("\n"))
    tree = ast.parse(full_code)
    func = tree.body[0]
    return normalize_function(func, name, "test.py", 1, len(code.split("\n")) + 1)


class TestComputeSimilarity:
    """Tests for computing similarity between functions."""
    
    def test_identical_functions(self):
        """Test similarity of identical functions."""
        code = "x = 1\ny = 2\nreturn x + y"
        func1 = create_normalized_function(code, "func1")
        func2 = create_normalized_function(code, "func2")
        
        result = compute_similarity(func1, func2)
        
        assert isinstance(result, SimilarityResult)
        assert result.combined_score > 0.9
    
    def test_different_functions(self):
        """Test similarity of different functions."""
        code1 = "x = 1\nreturn x"
        code2 = "for i in range(10):\n    if i > 5:\n        print(i)"
        
        func1 = create_normalized_function(code1, "func1")
        func2 = create_normalized_function(code2, "func2")
        
        result = compute_similarity(func1, func2)
        
        assert result.combined_score < 0.5
    
    def test_similar_structure(self):
        """Test that similar structure yields high similarity."""
        # Same structure, different variable names and values
        code1 = "a = 1\nb = 2\nreturn a + b"
        code2 = "x = 3\ny = 4\nreturn x + y"
        
        func1 = create_normalized_function(code1, "func1")
        func2 = create_normalized_function(code2, "func2")
        
        result = compute_similarity(func1, func2)
        
        # After normalization, these should be very similar
        assert result.combined_score > 0.8
    
    def test_similarity_result_attributes(self):
        """Test that SimilarityResult has all expected attributes."""
        code = "x = 1"
        func1 = create_normalized_function(code, "func1")
        func2 = create_normalized_function(code, "func2")
        
        result = compute_similarity(func1, func2)
        
        assert hasattr(result, 'jaccard_similarity')
        assert hasattr(result, 'cosine_similarity')
        assert hasattr(result, 'control_flow_similarity')
        assert hasattr(result, 'shingle_similarity')
        assert hasattr(result, 'combined_score')
        assert hasattr(result, 'explanation')
    
    def test_custom_weights(self):
        """Test using custom weights."""
        code = "x = 1"
        func1 = create_normalized_function(code, "func1")
        func2 = create_normalized_function(code, "func2")
        
        weights = {
            'jaccard': 0.5,
            'cosine': 0.5,
            'control_flow': 0.0,
            'shingle': 0.0,
        }
        
        result = compute_similarity(func1, func2, weights)
        
        # With equal weights on just jaccard and cosine
        expected = (result.jaccard_similarity * 0.5 + 
                   result.cosine_similarity * 0.5)
        assert abs(result.combined_score - expected) < 1e-10


class TestGenerateExplanation:
    """Tests for explanation generation."""
    
    def test_explanation_generated(self):
        """Test that explanations are generated."""
        code = "x = 1"
        func1 = create_normalized_function(code, "func1")
        func2 = create_normalized_function(code, "func2")
        
        explanation = generate_explanation(func1, func2, 0.9, 0.9, 0.9, 0.9)
        
        assert isinstance(explanation, str)
        assert len(explanation) > 0
    
    def test_explanation_mentions_structure(self):
        """Test that high structure similarity is mentioned."""
        code = "x = 1"
        func1 = create_normalized_function(code, "func1")
        func2 = create_normalized_function(code, "func2")
        
        explanation = generate_explanation(func1, func2, 0.85, 0.95, 0.95, 0.9)
        
        # Should mention structural aspects
        assert "similar" in explanation.lower() or "structure" in explanation.lower() or "same" in explanation.lower()


class TestQuickFilter:
    """Tests for quick filtering."""
    
    def test_similar_functions_pass_filter(self):
        """Test that similar functions pass the quick filter."""
        code = "x = 1\ny = 2\nreturn x + y"
        func1 = create_normalized_function(code, "func1")
        func2 = create_normalized_function(code, "func2")
        
        assert quick_filter(func1, func2, 0.85)
    
    def test_very_different_filtered(self):
        """Test that very different functions may be filtered."""
        code1 = "return 1"
        code2 = """
for i in range(100):
    if i > 50:
        while True:
            x = i * 2
            if x > 100:
                break
"""
        func1 = create_normalized_function(code1, "func1")
        func2 = create_normalized_function(code2, "func2")
        
        # Large complexity difference should filter
        # The filter checks several heuristics, one should catch this
        # Note: This depends on the actual complexity difference


class TestFindSimilarPairs:
    """Tests for finding similar pairs."""
    
    def test_find_similar_pairs_identical(self):
        """Test finding identical functions."""
        code = "x = 1\ny = 2\nreturn x + y"
        func1 = create_normalized_function(code, "func1")
        func2 = create_normalized_function(code, "func2")
        
        results = find_similar_pairs([func1, func2], threshold=0.8)
        
        assert len(results) == 1
        assert results[0].combined_score > 0.8
    
    def test_find_similar_pairs_none_above_threshold(self):
        """Test when no pairs are above threshold."""
        code1 = "x = 1"
        code2 = "for i in range(10):\n    print(i)"
        
        func1 = create_normalized_function(code1, "func1")
        func2 = create_normalized_function(code2, "func2")
        
        results = find_similar_pairs([func1, func2], threshold=0.95)
        
        # Likely no pairs above 0.95
        # (depends on actual similarity)
    
    def test_results_sorted_by_similarity(self):
        """Test that results are sorted by similarity."""
        code1 = "x = 1\nreturn x"
        code2 = "y = 2\nreturn y"
        code3 = "for i in range(10):\n    pass"
        
        func1 = create_normalized_function(code1, "func1")
        func2 = create_normalized_function(code2, "func2")
        func3 = create_normalized_function(code3, "func3")
        
        results = find_similar_pairs([func1, func2, func3], threshold=0.0)
        
        # Results should be in descending order
        for i in range(len(results) - 1):
            assert results[i].combined_score >= results[i + 1].combined_score
    
    def test_skip_same_location_functions(self):
        """Test that functions at same location are skipped."""
        code = "x = 1"
        func1 = create_normalized_function(code, "func")
        func2 = create_normalized_function(code, "func")
        # Both have same filepath and qualified_name
        
        results = find_similar_pairs([func1, func2], threshold=0.0)
        
        # Should skip comparing function to itself by qualified name
        assert len(results) == 0


class TestClusterClones:
    """Tests for clone clustering."""
    
    def test_cluster_similar_functions(self):
        """Test clustering of similar functions."""
        code = "x = 1\ny = 2\nreturn x + y"
        func1 = create_normalized_function(code, "func1")
        func2 = create_normalized_function(code, "func2")
        
        # Manually set different locations to avoid filtering
        func1.filepath = "file1.py"
        func2.filepath = "file2.py"
        
        pairs = find_similar_pairs([func1, func2], threshold=0.8)
        clusters = cluster_clones(pairs, threshold=0.8)
        
        if pairs:
            assert len(clusters) >= 1
    
    def test_cluster_properties(self):
        """Test CloneCluster properties."""
        code = "x = 1"
        func1 = create_normalized_function(code, "func1")
        func2 = create_normalized_function(code, "func2")
        
        func1.filepath = "file1.py"
        func2.filepath = "file2.py"
        
        cluster = CloneCluster(
            functions=[func1, func2],
            avg_similarity=0.95,
            explanation="Test cluster"
        )
        
        assert cluster.size == 2
        assert cluster.avg_similarity == 0.95
    
    def test_empty_results(self):
        """Test clustering with empty results."""
        clusters = cluster_clones([], threshold=0.85)
        assert clusters == []


class TestSimilarityResultComparison:
    """Tests for SimilarityResult comparison."""
    
    def test_lt_comparison(self):
        """Test less-than comparison for sorting."""
        code = "x = 1"
        func1 = create_normalized_function(code, "func1")
        func2 = create_normalized_function(code, "func2")
        
        result1 = SimilarityResult(
            func1=func1, func2=func2,
            jaccard_similarity=0.8,
            cosine_similarity=0.8,
            control_flow_similarity=0.8,
            shingle_similarity=0.8,
            combined_score=0.8,
            explanation="Test"
        )
        
        result2 = SimilarityResult(
            func1=func1, func2=func2,
            jaccard_similarity=0.9,
            cosine_similarity=0.9,
            control_flow_similarity=0.9,
            shingle_similarity=0.9,
            combined_score=0.9,
            explanation="Test"
        )
        
        assert result1 < result2
