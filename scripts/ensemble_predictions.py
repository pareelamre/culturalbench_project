#!/usr/bin/env python3
"""
Ensemble multiple model predictions using majority voting.

Usage:
    python scripts/ensemble_predictions.py \
        --mcq_preds pred1_mcq.tsv pred2_mcq.tsv pred3_mcq.tsv \
        --saq_preds pred1_saq.tsv pred2_saq.tsv pred3_saq.tsv \
        --output_dir ./submissions/ensemble
"""

import os
import argparse
import pandas as pd
from collections import Counter
import zipfile


def get_mcq_answer(row):
    """Extract answer letter from MCQ row."""
    for col in ["A", "B", "C", "D"]:
        if row[col] == "True" or row[col] == True:
            return col
    return "A"  # Default


def ensemble_mcq(pred_files):
    """Ensemble MCQ predictions using majority voting."""
    
    # Load all predictions
    dfs = [pd.read_csv(f, sep="\t") for f in pred_files]
    print(f"Loaded {len(dfs)} MCQ prediction files")
    
    # Extract answers from each
    all_answers = []
    for df in dfs:
        answers = df.apply(get_mcq_answer, axis=1).tolist()
        all_answers.append(answers)
    
    # Majority vote for each question
    results = []
    mcq_ids = dfs[0]["MCQID"].tolist()
    
    for i, mcq_id in enumerate(mcq_ids):
        votes = [answers[i] for answers in all_answers]
        winner = Counter(votes).most_common(1)[0][0]
        
        results.append({
            "MCQID": mcq_id,
            "A": "True" if winner == "A" else "False",
            "B": "True" if winner == "B" else "False",
            "C": "True" if winner == "C" else "False",
            "D": "True" if winner == "D" else "False",
        })
        
        # Show disagreements
        if len(set(votes)) > 1 and i < 10:
            print(f"  {mcq_id}: votes={votes} -> {winner}")
    
    return pd.DataFrame(results)


def ensemble_saq(pred_files):
    """Ensemble SAQ predictions using majority voting."""
    
    # Load all predictions
    dfs = [pd.read_csv(f, sep="\t") for f in pred_files]
    print(f"Loaded {len(dfs)} SAQ prediction files")
    
    # Majority vote for each question
    results = []
    ids = dfs[0]["ID"].tolist()
    
    for i, saq_id in enumerate(ids):
        votes = [df.iloc[i]["answer"] for df in dfs]
        
        # Normalize answers for comparison
        votes_normalized = [str(v).strip().lower() for v in votes]
        winner_normalized = Counter(votes_normalized).most_common(1)[0][0]
        
        # Get original form of winner
        for v, vn in zip(votes, votes_normalized):
            if vn == winner_normalized:
                winner = v
                break
        
        results.append({
            "ID": saq_id,
            "answer": winner,
        })
        
        # Show disagreements
        if len(set(votes_normalized)) > 1 and i < 10:
            print(f"  {saq_id}: votes={votes} -> {winner}")
    
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description="Ensemble predictions")
    parser.add_argument("--mcq_preds", nargs="+", help="MCQ prediction TSV files")
    parser.add_argument("--saq_preds", nargs="+", help="SAQ prediction TSV files")
    parser.add_argument("--output_dir", type=str, default="./submissions/ensemble")
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Ensemble MCQ
    if args.mcq_preds:
        print(f"\n=== Ensembling MCQ from {len(args.mcq_preds)} models ===")
        mcq_df = ensemble_mcq(args.mcq_preds)
        mcq_output = os.path.join(args.output_dir, "mcq_prediction.tsv")
        mcq_df.to_csv(mcq_output, sep="\t", index=False)
        print(f"Saved to {mcq_output}")
    
    # Ensemble SAQ
    if args.saq_preds:
        print(f"\n=== Ensembling SAQ from {len(args.saq_preds)} models ===")
        saq_df = ensemble_saq(args.saq_preds)
        saq_output = os.path.join(args.output_dir, "saq_prediction.tsv")
        saq_df.to_csv(saq_output, sep="\t", index=False)
        print(f"Saved to {saq_output}")
    
    # Create zip
    if args.mcq_preds and args.saq_preds:
        zip_path = os.path.join(args.output_dir, "submission.zip")
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.write(os.path.join(args.output_dir, "mcq_prediction.tsv"), "mcq_prediction.tsv")
            zf.write(os.path.join(args.output_dir, "saq_prediction.tsv"), "saq_prediction.tsv")
        print(f"\nCreated submission zip: {zip_path}")


if __name__ == "__main__":
    main()