"""Post-processing utilities for formatting submissions."""

import logging
from typing import List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


def format_mcq_submission(
    predictions_df: pd.DataFrame,
    output_path: str,
    id_column: str = "MCQID",
    prediction_column: str = "prediction",
) -> pd.DataFrame:
    """
    Format MCQ predictions for leaderboard submission.
    
    Expected format: MCQID, answer_choice
    
    Args:
        predictions_df: DataFrame with predictions
        output_path: Path to save submission file
        id_column: Name of ID column
        prediction_column: Name of prediction column
        
    Returns:
        Formatted submission DataFrame
    """
    submission = pd.DataFrame({
        "MCQID": predictions_df[id_column],
        "answer_choice": predictions_df[prediction_column],
    })
    
    # Validate predictions
    valid_choices = {"A", "B", "C", "D"}
    invalid_mask = ~submission["answer_choice"].isin(valid_choices)
    invalid_count = invalid_mask.sum()
    
    if invalid_count > 0:
        logger.warning(f"Found {invalid_count} invalid MCQ predictions. Setting to 'A' as default.")
        submission.loc[invalid_mask, "answer_choice"] = "A"
    
    # Save
    submission.to_csv(output_path, index=False)
    logger.info(f"MCQ submission saved to: {output_path}")
    logger.info(f"Total predictions: {len(submission)}")
    
    return submission


def format_saq_submission(
    predictions_df: pd.DataFrame,
    output_path: str,
    id_column: str = "ID",
    prediction_column: str = "prediction",
) -> pd.DataFrame:
    """
    Format SAQ predictions for leaderboard submission.
    
    Expected format: ID, answer
    
    Args:
        predictions_df: DataFrame with predictions
        output_path: Path to save submission file
        id_column: Name of ID column
        prediction_column: Name of prediction column
        
    Returns:
        Formatted submission DataFrame
    """
    submission = pd.DataFrame({
        "ID": predictions_df[id_column],
        "answer": predictions_df[prediction_column],
    })
    
    # Clean up empty predictions
    empty_mask = submission["answer"].isna() | (submission["answer"] == "")
    empty_count = empty_mask.sum()
    
    if empty_count > 0:
        logger.warning(f"Found {empty_count} empty SAQ predictions. Setting to 'unknown'.")
        submission.loc[empty_mask, "answer"] = "unknown"
    
    # Save
    submission.to_csv(output_path, index=False)
    logger.info(f"SAQ submission saved to: {output_path}")
    logger.info(f"Total predictions: {len(submission)}")
    
    return submission


def combine_submissions(
    mcq_submission_path: str,
    saq_submission_path: str,
    output_path: str,
) -> None:
    """
    Combine MCQ and SAQ submissions into single file if needed.
    
    Args:
        mcq_submission_path: Path to MCQ submission
        saq_submission_path: Path to SAQ submission
        output_path: Path to save combined submission
    """
    mcq_df = pd.read_csv(mcq_submission_path)
    saq_df = pd.read_csv(saq_submission_path)
    
    # Standardize column names
    mcq_df = mcq_df.rename(columns={"MCQID": "ID", "answer_choice": "prediction"})
    saq_df = saq_df.rename(columns={"answer": "prediction"})
    
    # Add task indicator
    mcq_df["task"] = "mcq"
    saq_df["task"] = "saq"
    
    # Combine
    combined = pd.concat([mcq_df, saq_df], ignore_index=True)
    combined.to_csv(output_path, index=False)
    
    logger.info(f"Combined submission saved to: {output_path}")
    logger.info(f"MCQ: {len(mcq_df)}, SAQ: {len(saq_df)}, Total: {len(combined)}")


def validate_submission(
    submission_path: str,
    task: str,
    expected_ids: Optional[List[str]] = None,
) -> dict:
    """
    Validate a submission file.
    
    Args:
        submission_path: Path to submission file
        task: Task type ('mcq' or 'saq')
        expected_ids: Optional list of expected IDs
        
    Returns:
        Validation report dictionary
    """
    df = pd.read_csv(submission_path)
    
    report = {
        "valid": True,
        "total_rows": len(df),
        "errors": [],
        "warnings": [],
    }
    
    # Check required columns
    if task == "mcq":
        required_cols = ["MCQID", "answer_choice"]
    else:
        required_cols = ["ID", "answer"]
    
    missing_cols = set(required_cols) - set(df.columns)
    if missing_cols:
        report["valid"] = False
        report["errors"].append(f"Missing columns: {missing_cols}")
    
    # Check for duplicates
    id_col = "MCQID" if task == "mcq" else "ID"
    if id_col in df.columns:
        duplicates = df[id_col].duplicated().sum()
        if duplicates > 0:
            report["valid"] = False
            report["errors"].append(f"Found {duplicates} duplicate IDs")
    
    # Check prediction values for MCQ
    if task == "mcq" and "answer_choice" in df.columns:
        invalid = ~df["answer_choice"].isin(["A", "B", "C", "D"])
        if invalid.sum() > 0:
            report["warnings"].append(f"Found {invalid.sum()} invalid answer choices")
    
    # Check for empty predictions
    pred_col = "answer_choice" if task == "mcq" else "answer"
    if pred_col in df.columns:
        empty = df[pred_col].isna() | (df[pred_col] == "")
        if empty.sum() > 0:
            report["warnings"].append(f"Found {empty.sum()} empty predictions")
    
    # Check expected IDs
    if expected_ids is not None and id_col in df.columns:
        submitted_ids = set(df[id_col])
        expected_set = set(expected_ids)
        
        missing = expected_set - submitted_ids
        extra = submitted_ids - expected_set
        
        if missing:
            report["valid"] = False
            report["errors"].append(f"Missing {len(missing)} expected IDs")
        if extra:
            report["warnings"].append(f"Found {len(extra)} unexpected IDs")
    
    return report
