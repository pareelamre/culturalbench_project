"""Evaluation metrics for MCQ and SAQ tasks."""

import re
import logging
from typing import List, Dict, Any, Optional
from collections import Counter

import numpy as np

logger = logging.getLogger(__name__)


def compute_mcq_metrics(
    predictions: List[str],
    references: List[str],
    ids: Optional[List[str]] = None,
    countries: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Compute metrics for MCQ task.
    
    Args:
        predictions: List of predicted answers (A, B, C, or D)
        references: List of ground truth answers
        ids: Optional list of question IDs
        countries: Optional list of countries for breakdown
        
    Returns:
        Dictionary of metrics
    """
    assert len(predictions) == len(references), "Predictions and references must have same length"
    
    # Normalize predictions and references
    predictions = [p.strip().upper() if p else "" for p in predictions]
    references = [r.strip().upper() for r in references]
    
    # Overall accuracy
    correct = sum(p == r for p, r in zip(predictions, references))
    accuracy = correct / len(references) if references else 0.0
    
    metrics = {
        "accuracy": accuracy,
        "correct": correct,
        "total": len(references),
    }
    
    # Per-answer accuracy
    answer_correct = Counter()
    answer_total = Counter()
    
    for pred, ref in zip(predictions, references):
        answer_total[ref] += 1
        if pred == ref:
            answer_correct[ref] += 1
    
    for answer in ["A", "B", "C", "D"]:
        if answer_total[answer] > 0:
            metrics[f"accuracy_{answer}"] = answer_correct[answer] / answer_total[answer]
        else:
            metrics[f"accuracy_{answer}"] = 0.0
    
    # Per-country accuracy (if provided)
    if countries:
        country_correct = Counter()
        country_total = Counter()
        
        for pred, ref, country in zip(predictions, references, countries):
            country_total[country] += 1
            if pred == ref:
                country_correct[country] += 1
        
        for country in set(countries):
            if country_total[country] > 0:
                metrics[f"accuracy_{country}"] = country_correct[country] / country_total[country]
    
    # Invalid predictions (not A, B, C, or D)
    invalid = sum(p not in ["A", "B", "C", "D"] for p in predictions)
    metrics["invalid_rate"] = invalid / len(predictions) if predictions else 0.0
    
    return metrics


def compute_saq_metrics(
    predictions: List[str],
    references: List[List[str]],
    ids: Optional[List[str]] = None,
    countries: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Compute metrics for SAQ task.
    
    SAQ uses relaxed matching - a prediction is correct if it matches
    any of the accepted answers (case-insensitive).
    
    Args:
        predictions: List of predicted answers
        references: List of lists of acceptable answers
        ids: Optional list of question IDs
        countries: Optional list of countries for breakdown
        
    Returns:
        Dictionary of metrics
    """
    assert len(predictions) == len(references), "Predictions and references must have same length"
    
    # Normalize predictions
    predictions = [normalize_answer(p) for p in predictions]
    
    # Compute matches
    matches = []
    for pred, refs in zip(predictions, references):
        # Normalize all reference answers
        normalized_refs = [normalize_answer(r) for r in refs]
        
        # Check if prediction matches any reference
        is_match = any(
            fuzzy_match(pred, ref) for ref in normalized_refs
        )
        matches.append(is_match)
    
    # Overall accuracy
    correct = sum(matches)
    accuracy = correct / len(references) if references else 0.0
    
    metrics = {
        "accuracy": accuracy,
        "correct": correct,
        "total": len(references),
    }
    
    # Exact match rate
    exact_matches = []
    for pred, refs in zip(predictions, references):
        normalized_refs = [normalize_answer(r) for r in refs]
        is_exact = pred in normalized_refs
        exact_matches.append(is_exact)
    
    metrics["exact_match"] = sum(exact_matches) / len(references) if references else 0.0
    
    # Per-country accuracy (if provided)
    if countries:
        country_correct = Counter()
        country_total = Counter()
        
        for match, country in zip(matches, countries):
            country_total[country] += 1
            if match:
                country_correct[country] += 1
        
        for country in set(countries):
            if country_total[country] > 0:
                metrics[f"accuracy_{country}"] = country_correct[country] / country_total[country]
    
    # Empty predictions
    empty = sum(not p.strip() for p in predictions)
    metrics["empty_rate"] = empty / len(predictions) if predictions else 0.0
    
    return metrics


def normalize_answer(answer: str) -> str:
    """
    Normalize answer string for comparison.
    
    Args:
        answer: Raw answer string
        
    Returns:
        Normalized answer string
    """
    if not answer:
        return ""
    
    answer = str(answer).lower().strip()
    
    # Remove common articles
    answer = re.sub(r'\b(a|an|the)\b', ' ', answer)
    
    # Remove punctuation
    answer = re.sub(r'[^\w\s]', '', answer)
    
    # Remove extra whitespace
    answer = ' '.join(answer.split())
    
    return answer


def fuzzy_match(pred: str, ref: str, threshold: float = 0.8) -> bool:
    """
    Check if prediction fuzzy-matches reference.
    
    Args:
        pred: Predicted answer (normalized)
        ref: Reference answer (normalized)
        threshold: Similarity threshold
        
    Returns:
        True if match, False otherwise
    """
    if not pred or not ref:
        return False
    
    # Exact match
    if pred == ref:
        return True
    
    # Substring match (either direction)
    if pred in ref or ref in pred:
        return True
    
    # Token overlap
    pred_tokens = set(pred.split())
    ref_tokens = set(ref.split())
    
    if pred_tokens and ref_tokens:
        overlap = len(pred_tokens & ref_tokens)
        max_tokens = max(len(pred_tokens), len(ref_tokens))
        if overlap / max_tokens >= threshold:
            return True
    
    return False


def compute_metrics_from_predictions(
    predictions_df,
    task: str = "mcq",
) -> Dict[str, float]:
    """
    Compute metrics from a predictions DataFrame.
    
    Args:
        predictions_df: DataFrame with predictions and references
        task: Task type ('mcq' or 'saq')
        
    Returns:
        Dictionary of metrics
    """
    if task == "mcq":
        return compute_mcq_metrics(
            predictions=predictions_df["prediction"].tolist(),
            references=predictions_df["reference"].tolist(),
            ids=predictions_df.get("id", predictions_df.get("MCQID")).tolist(),
            countries=predictions_df["country"].tolist() if "country" in predictions_df else None,
        )
    else:
        return compute_saq_metrics(
            predictions=predictions_df["prediction"].tolist(),
            references=predictions_df["references"].tolist(),  # List of lists
            ids=predictions_df["id"].tolist() if "id" in predictions_df else None,
            countries=predictions_df["country"].tolist() if "country" in predictions_df else None,
        )


def format_metrics_report(metrics: Dict[str, float], task: str = "mcq") -> str:
    """
    Format metrics as a readable report.
    
    Args:
        metrics: Dictionary of metrics
        task: Task type
        
    Returns:
        Formatted string report
    """
    lines = [
        f"{'='*50}",
        f"  {task.upper()} Evaluation Results",
        f"{'='*50}",
        "",
        f"Overall Accuracy: {metrics['accuracy']:.4f} ({metrics['correct']}/{metrics['total']})",
        "",
    ]
    
    if task == "mcq":
        lines.extend([
            "Per-Answer Accuracy:",
            f"  A: {metrics.get('accuracy_A', 0):.4f}",
            f"  B: {metrics.get('accuracy_B', 0):.4f}",
            f"  C: {metrics.get('accuracy_C', 0):.4f}",
            f"  D: {metrics.get('accuracy_D', 0):.4f}",
            "",
            f"Invalid Response Rate: {metrics.get('invalid_rate', 0):.4f}",
        ])
    else:
        lines.extend([
            f"Exact Match: {metrics.get('exact_match', 0):.4f}",
            f"Empty Response Rate: {metrics.get('empty_rate', 0):.4f}",
        ])
    
    # Add country breakdown if available
    country_metrics = {k: v for k, v in metrics.items() if k.startswith("accuracy_") and len(k) <= 15}
    if len(country_metrics) > 4:  # More than just A, B, C, D
        lines.extend(["", "Per-Country Accuracy:"])
        for key, value in sorted(country_metrics.items()):
            if key not in ["accuracy_A", "accuracy_B", "accuracy_C", "accuracy_D"]:
                country = key.replace("accuracy_", "")
                lines.append(f"  {country}: {value:.4f}")
    
    lines.append(f"{'='*50}")
    
    return "\n".join(lines)
