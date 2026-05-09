#!/usr/bin/env python3
"""
Ablation Study Runner for CulturalBench

Systematically compares:
- Training methods: LoRA, Prompt Tuning, Prefix Tuning, (IA)³
- Self-consistency vs Greedy decoding
- Hyperparameter variations (LoRA rank, prompt length, etc.)

Generates comprehensive results summary and submission files.

Usage:
    python scripts/run_ablation.py --study all
    python scripts/run_ablation.py --study methods --task mcq
    python scripts/run_ablation.py --study lora_ranks --task both
"""

import os
import sys
import json
import argparse
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List
import subprocess

import yaml
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import setup_logging

logger = logging.getLogger(__name__)


STUDY_CONFIGS = {
    # Compare all training methods
    "methods": [
        {"method": "lora", "lora_r": 16},
        {"method": "prompt_tuning", "num_virtual_tokens": 20},
        {"method": "prefix_tuning", "num_virtual_tokens": 30},
        {"method": "ia3"},
    ],
    
    # LoRA rank ablation
    "lora_ranks": [
        {"method": "lora", "lora_r": 4},
        {"method": "lora", "lora_r": 8},
        {"method": "lora", "lora_r": 16},
        {"method": "lora", "lora_r": 32},
        {"method": "lora", "lora_r": 64},
    ],
    
    # Prompt tuning length ablation
    "prompt_lengths": [
        {"method": "prompt_tuning", "num_virtual_tokens": 10},
        {"method": "prompt_tuning", "num_virtual_tokens": 20},
        {"method": "prompt_tuning", "num_virtual_tokens": 30},
        {"method": "prompt_tuning", "num_virtual_tokens": 50},
    ],
    
    # Self-consistency ablation
    "self_consistency": [
        {"method": "lora", "lora_r": 16, "self_consistency": False},
        {"method": "lora", "lora_r": 16, "self_consistency": True, "sc_samples": 3},
        {"method": "lora", "lora_r": 16, "self_consistency": True, "sc_samples": 5},
        {"method": "lora", "lora_r": 16, "self_consistency": True, "sc_samples": 7},
    ],
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run Ablation Studies")
    
    parser.add_argument(
        "--study",
        type=str,
        required=True,
        choices=list(STUDY_CONFIGS.keys()) + ["all", "custom"],
        help="Ablation study to run",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="both",
        choices=["mcq", "saq", "both"],
        help="Task(s) to evaluate",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment_config.yaml",
        help="Base config file",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="./ablation_results")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--dry_run", action="store_true", help="Print commands without running")
    
    return parser.parse_args()


def build_experiment_command(
    exp_config: Dict[str, Any],
    task: str,
    base_config: str,
    output_dir: str,
    epochs: int,
    seed: int,
    debug: bool = False,
) -> List[str]:
    """Build command for single experiment."""
    
    cmd = [
        "python", "scripts/run_experiment.py",
        "--method", exp_config["method"],
        "--task", task,
        "--config", base_config,
        "--epochs", str(epochs),
        "--seed", str(seed),
        "--generate_submission",
    ]
    
    # Add method-specific args
    if "lora_r" in exp_config:
        cmd.extend(["--lora_r", str(exp_config["lora_r"])])
    
    if "num_virtual_tokens" in exp_config:
        cmd.extend(["--num_virtual_tokens", str(exp_config["num_virtual_tokens"])])
    
    # Self-consistency
    if exp_config.get("self_consistency"):
        cmd.append("--self_consistency")
        if "sc_samples" in exp_config:
            cmd.extend(["--sc_samples", str(exp_config["sc_samples"])])
    
    # Output directory
    exp_name = build_experiment_name(exp_config)
    exp_output = os.path.join(output_dir, exp_name)
    cmd.extend(["--output_dir", exp_output])
    
    if debug:
        cmd.append("--debug")
    
    return cmd


def build_experiment_name(exp_config: Dict[str, Any]) -> str:
    """Build experiment name from config."""
    parts = [exp_config["method"]]
    
    if "lora_r" in exp_config:
        parts.append(f"r{exp_config['lora_r']}")
    
    if "num_virtual_tokens" in exp_config:
        parts.append(f"vt{exp_config['num_virtual_tokens']}")
    
    if exp_config.get("self_consistency"):
        sc_samples = exp_config.get("sc_samples", 5)
        parts.append(f"sc{sc_samples}")
    else:
        parts.append("greedy")
    
    return "_".join(parts)


def run_experiment(cmd: List[str], dry_run: bool = False) -> bool:
    """Run single experiment."""
    cmd_str = " ".join(cmd)
    logger.info(f"Running: {cmd_str}")
    
    if dry_run:
        return True
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=False)
        return result.returncode == 0
    except subprocess.CalledProcessError as e:
        logger.error(f"Experiment failed: {e}")
        return False


def collect_results(output_dir: str) -> pd.DataFrame:
    """Collect results from all experiments."""
    results = []
    
    for exp_dir in Path(output_dir).iterdir():
        if not exp_dir.is_dir():
            continue
        
        for task_dir in exp_dir.iterdir():
            if not task_dir.is_dir():
                continue
            
            info_path = task_dir / "experiment_info.json"
            if not info_path.exists():
                continue
            
            with open(info_path) as f:
                info = json.load(f)
            
            results.append({
                "experiment": exp_dir.name,
                "task": task_dir.name,
                "method": info.get("method"),
                "trainable_params": info.get("trainable_params"),
                "trainable_percent": info.get("trainable_percent"),
                "self_consistency": info.get("self_consistency"),
                "epochs": info.get("epochs"),
                "batch_size": info.get("batch_size"),
                "learning_rate": info.get("learning_rate"),
            })
    
    return pd.DataFrame(results)


def generate_summary_report(results_df: pd.DataFrame, output_path: str):
    """Generate summary report."""
    
    report = []
    report.append("# CulturalBench Ablation Study Results")
    report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Summary table
    report.append("## Results Summary\n")
    report.append(results_df.to_markdown(index=False))
    
    # Method comparison
    report.append("\n## Method Comparison\n")
    if "method" in results_df.columns:
        method_summary = results_df.groupby("method").agg({
            "trainable_params": "mean",
            "trainable_percent": "mean",
        }).round(2)
        report.append(method_summary.to_markdown())
    
    # Write report
    with open(output_path, "w") as f:
        f.write("\n".join(report))
    
    logger.info(f"Summary report saved to {output_path}")


def create_final_submission(output_dir: str, submission_dir: str):
    """Create final submission zip file."""
    import zipfile
    
    os.makedirs(submission_dir, exist_ok=True)
    
    # Find best submissions (just use first found for now)
    mcq_path = None
    saq_path = None
    
    for exp_dir in Path(output_dir).iterdir():
        submissions_path = Path("./submissions")
        if submissions_path.exists():
            mcq_file = submissions_path / "mcq_prediction.tsv"
            saq_file = submissions_path / "saq_prediction.tsv"
            
            if mcq_file.exists() and mcq_path is None:
                mcq_path = mcq_file
            if saq_file.exists() and saq_path is None:
                saq_path = saq_file
    
    # Create zip
    zip_path = os.path.join(submission_dir, "submission.zip")
    with zipfile.ZipFile(zip_path, "w") as zf:
        if mcq_path:
            zf.write(mcq_path, "mcq_prediction.tsv")
        if saq_path:
            zf.write(saq_path, "saq_prediction.tsv")
    
    logger.info(f"Final submission created: {zip_path}")
    return zip_path


def main():
    args = parse_args()
    
    # Setup logging
    setup_logging(log_level="DEBUG" if args.debug else "INFO")
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"{args.study}_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    
    logger.info("=" * 60)
    logger.info(f"CulturalBench Ablation Study: {args.study}")
    logger.info("=" * 60)
    
    # Get study configurations
    if args.study == "all":
        study_configs = []
        for configs in STUDY_CONFIGS.values():
            study_configs.extend(configs)
    else:
        study_configs = STUDY_CONFIGS[args.study]
    
    logger.info(f"Running {len(study_configs)} experiments")
    
    # Determine tasks
    tasks = ["mcq", "saq"] if args.task == "both" else [args.task]
    
    # Run experiments
    successful = 0
    failed = 0
    
    for exp_config in study_configs:
        for task in tasks:
            cmd = build_experiment_command(
                exp_config=exp_config,
                task=task,
                base_config=args.config,
                output_dir=output_dir,
                epochs=args.epochs,
                seed=args.seed,
                debug=args.debug,
            )
            
            success = run_experiment(cmd, dry_run=args.dry_run)
            if success:
                successful += 1
            else:
                failed += 1
    
    # Collect and summarize results
    if not args.dry_run:
        logger.info("\nCollecting results...")
        results_df = collect_results(output_dir)
        
        if not results_df.empty:
            # Save results
            results_df.to_csv(os.path.join(output_dir, "results.csv"), index=False)
            
            # Generate report
            generate_summary_report(
                results_df,
                os.path.join(output_dir, "REPORT.md")
            )
            
            # Create final submission
            create_final_submission(output_dir, "./submissions")
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("Ablation Study Complete")
    logger.info(f"Successful: {successful}, Failed: {failed}")
    logger.info(f"Results: {output_dir}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
