"""Data preprocessing and prompt engineering utilities."""

import re
import json
import ast
from typing import Optional, Union

import pandas as pd


def load_mcq_data(filepath: str) -> pd.DataFrame:
    """
    Load and preprocess MCQ dataset.
    
    Args:
        filepath: Path to MCQ CSV file
        
    Returns:
        Preprocessed DataFrame
    """
    df = pd.read_csv(filepath)
    
    # Ensure consistent column types
    df["MCQID"] = df["MCQID"].astype(str)
    df["ID"] = df["ID"].astype(str)
    df["country"] = df["country"].astype(str)
    df["prompt"] = df["prompt"].astype(str)
    
    # Parse choices JSON if present
    if "choices" in df.columns:
        df["choices_dict"] = df["choices"].apply(_safe_parse_json)
    
    return df


def load_saq_data(filepath: str) -> pd.DataFrame:
    """
    Load and preprocess SAQ dataset.
    
    Args:
        filepath: Path to SAQ CSV file
        
    Returns:
        Preprocessed DataFrame
    """
    df = pd.read_csv(filepath)
    
    # Ensure consistent column types
    df["ID"] = df["ID"].astype(str)
    df["country"] = df["country"].astype(str)
    
    # Parse annotations if present (training data)
    if "annotations" in df.columns:
        df["annotations_parsed"] = df["annotations"].apply(_safe_parse_annotations)
        df["primary_answer"] = df["annotations_parsed"].apply(_get_primary_answer)
        df["all_answers"] = df["annotations_parsed"].apply(_get_all_answers)
    
    return df


def _safe_parse_json(json_str: str) -> dict:
    """Safely parse JSON string."""
    try:
        return json.loads(json_str)
    except (json.JSONDecodeError, TypeError):
        try:
            return ast.literal_eval(json_str)
        except (ValueError, SyntaxError):
            return {}


def _safe_parse_annotations(ann_str: str) -> list:
    """Safely parse annotation string."""
    try:
        return ast.literal_eval(ann_str)
    except (ValueError, SyntaxError):
        return []


def _get_primary_answer(annotations: list) -> str:
    """Get the most common answer from annotations."""
    if not annotations:
        return ""
    
    # Sort by count (descending) and return first English answer
    sorted_anns = sorted(annotations, key=lambda x: x.get("count", 0), reverse=True)
    
    for ann in sorted_anns:
        en_answers = ann.get("en_answers", [])
        if en_answers:
            return en_answers[0]
    
    return ""


def _get_all_answers(annotations: list) -> list:
    """Get all unique English answers from annotations."""
    all_answers = []
    for ann in annotations:
        en_answers = ann.get("en_answers", [])
        all_answers.extend(en_answers)
    return list(set(all_answers))


def create_mcq_prompt(
    question: str,
    choices: Optional[dict] = None,
    system_prompt: Optional[str] = None,
    few_shot_examples: Optional[list] = None,
    context: Optional[str] = None,
    answer_format: str = "json",
) -> str:
    """
    Create a formatted prompt for MCQ task.
    
    Args:
        question: The question text (may include choices already)
        choices: Optional dictionary of choices {A: ..., B: ..., etc.}
        system_prompt: Optional system instruction
        few_shot_examples: Optional list of few-shot examples
        context: Optional RAG context to include
        answer_format: "json" or "letter"
        
    Returns:
        Formatted prompt string
    """
    if system_prompt is None:
        answer_format_norm = (answer_format or "json").strip().lower()
        if answer_format_norm == "letter":
            system_prompt = (
                "You are a helpful assistant with knowledge about cultures worldwide. "
                "Answer the multiple choice question by selecting the correct option. "
                "Respond ONLY with the letter A, B, C, or D."
            )
        else:
            system_prompt = (
                "You are a helpful assistant with knowledge about cultures worldwide. "
                "Answer the multiple choice question by selecting the correct option. "
                'Respond ONLY with JSON: {"answer_choice": "X"} where X is A, B, C, or D.'
            )
    
    # Build prompt parts
    parts = []
    
    # Add RAG context if provided
    if isinstance(context, str) and context.strip():
        parts.append("Use the following cultural knowledge to help answer the question.")
        parts.append("")
        parts.append("Context:")
        parts.append(context.strip())
        parts.append("")

    # Add few-shot examples if provided
    if few_shot_examples:
        answer_format_norm = (answer_format or "json").strip().lower()
        for ex in few_shot_examples:
            parts.append(f"Question: {ex['question']}")
            if answer_format_norm == "letter":
                parts.append(f"Answer: {ex['answer']}")
            else:
                parts.append(f'Answer: {{"answer_choice": "{ex["answer"]}"}}')
            parts.append("")  # Empty line separator
    
    # Add the actual question
    # The prompt field already contains the formatted question with choices
    parts.append(question.strip())
    
    prompt_body = "\n".join(parts)
    
    # Format for Llama3 Instruct
    formatted_prompt = format_llama3_prompt(system_prompt, prompt_body)
    
    return formatted_prompt


def create_saq_prompt(
    question: str,
    country: Optional[str] = None,
    system_prompt: Optional[str] = None,
    few_shot_examples: Optional[list] = None,
    use_english: bool = True,
    context: Optional[str] = None,
) -> str:
    """
    Create a formatted prompt for SAQ task.
    
    Args:
        question: The question text
        country: Optional country context
        system_prompt: Optional system instruction
        few_shot_examples: Optional list of few-shot examples
        use_english: Whether to use English question version
        context: Optional RAG context to include
        
    Returns:
        Formatted prompt string
    """
    if system_prompt is None:
        system_prompt = (
            "You are a helpful assistant with extensive knowledge about cultures worldwide. "
            "Answer the cultural question concisely. Provide a brief, direct answer (1-5 words)."
        )
    
    # Build prompt parts
    parts = []
    
    # Add RAG context if provided
    if isinstance(context, str) and context.strip():
        parts.append("Use the following travel and cultural knowledge to help answer the question.")
        parts.append("")
        parts.append("Context:")
        parts.append(context.strip())
        parts.append("")

    # Add few-shot examples if provided
    if few_shot_examples:
        for ex in few_shot_examples:
            parts.append(f"Question: {ex['question']}")
            parts.append(f"Answer: {ex['answer']}")
            parts.append("")  # Empty line separator
    
    # Add the actual question
    parts.append(f"Question: {question.strip()}")
    parts.append("Answer:")
    
    prompt_body = "\n".join(parts)
    
    # Format for Llama3 Instruct
    formatted_prompt = format_llama3_prompt(system_prompt, prompt_body)
    
    return formatted_prompt


def format_llama3_prompt(system: str, user: str) -> str:
    """
    Format prompt for Llama3-Instruct chat template.
    
    Args:
        system: System message
        user: User message
        
    Returns:
        Formatted prompt string
    """
    # Llama3 Instruct format
    prompt = (
        "<|begin_of_text|>"
        "<|start_header_id|>system<|end_header_id|>\n\n"
        f"{system}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{user}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    return prompt


def parse_mcq_response(response: str) -> str:
    """
    Parse MCQ response to extract answer choice.
    
    Args:
        response: Model's raw response string
        
    Returns:
        Single letter answer (A, B, C, or D) or empty string if parsing fails
    """
    response = response.strip()
    
    # Try to parse as JSON first
    try:
        # Find JSON pattern in response
        json_match = re.search(r'\{[^}]*"answer_choice"[^}]*\}', response)
        if json_match:
            parsed = json.loads(json_match.group())
            answer = parsed.get("answer_choice", "").strip().upper()
            if answer in ["A", "B", "C", "D"]:
                return answer
    except (json.JSONDecodeError, AttributeError):
        pass
    
    # Fallback: Look for standalone letter
    # Match patterns like "A", "A.", "(A)", "Answer: A"
    patterns = [
        r'"answer_choice"\s*:\s*"([A-D])"',  # JSON format
        r'\b([A-D])\b(?:\s*\.|$)',            # Letter with period or end
        r'\(([A-D])\)',                        # Letter in parentheses
        r'(?:answer|choice)(?:\s*:)?\s*([A-D])\b',  # "Answer: A"
        r'^([A-D])$',                          # Just the letter
    ]
    
    for pattern in patterns:
        match = re.search(pattern, response, re.IGNORECASE)
        if match:
            return match.group(1).upper()
    
    # Last resort: find any A-D letter
    for char in response:
        if char.upper() in ["A", "B", "C", "D"]:
            return char.upper()
    
    return ""


def parse_saq_response(response: str) -> str:
    """
    Parse SAQ response to extract answer.
    
    Args:
        response: Model's raw response string
        
    Returns:
        Cleaned answer string
    """
    response = response.strip()
    
    # Remove common prefixes
    prefixes_to_remove = [
        "Answer:",
        "The answer is",
        "A:",
    ]
    
    for prefix in prefixes_to_remove:
        if response.lower().startswith(prefix.lower()):
            response = response[len(prefix):].strip()
    
    # Remove quotes
    response = response.strip('"\'')
    
    # Take first line if multiple lines
    response = response.split('\n')[0].strip()

    # If the model lists multiple answers, keep the first segment
    for sep in [",", ";", "/", "|"]:
        if sep in response:
            response = response.split(sep)[0].strip()
            break
    # Handle conjunction-separated lists when the answer is long
    if len(response.split()) > 4:
        for sep in [" and ", " or "]:
            if sep in response:
                response = response.split(sep)[0].strip()
                break

    # Remove trailing punctuation
    response = response.rstrip('.')
    
    return response


def get_few_shot_examples_mcq(
    train_df: pd.DataFrame,
    country: Optional[str] = None,
    n_examples: int = 3,
    seed: int = 42,
) -> list:
    """
    Get few-shot examples for MCQ task.
    
    Args:
        train_df: Training DataFrame
        country: Optional country to filter by
        n_examples: Number of examples to retrieve
        seed: Random seed for reproducibility
        
    Returns:
        List of example dictionaries
    """
    df = train_df.copy()
    
    # Filter by country if specified
    if country:
        country_df = df[df["country"] == country]
        if len(country_df) >= n_examples:
            df = country_df
    
    # Sample examples
    samples = df.sample(n=min(n_examples, len(df)), random_state=seed)
    
    examples = []
    for _, row in samples.iterrows():
        # Extract question part from prompt (before choices)
        prompt = row["prompt"]
        question_match = re.search(r'^(.+?)(?:\s*Without any explanation)', prompt, re.DOTALL)
        question = question_match.group(1) if question_match else prompt.split('\n')[0]
        
        examples.append({
            "question": question.strip(),
            "answer": row["answer_idx"]
        })
    
    return examples


def get_few_shot_examples_saq(
    train_df: pd.DataFrame,
    country: Optional[str] = None,
    n_examples: int = 3,
    seed: int = 42,
) -> list:
    """
    Get few-shot examples for SAQ task.
    
    Args:
        train_df: Training DataFrame
        country: Optional country to filter by
        n_examples: Number of examples to retrieve
        seed: Random seed for reproducibility
        
    Returns:
        List of example dictionaries
    """
    df = train_df.copy()
    
    # Filter by country if specified
    if country:
        country_df = df[df["country"] == country]
        if len(country_df) >= n_examples:
            df = country_df
    
    # Ensure we have primary answers
    if "primary_answer" not in df.columns:
        df = load_saq_data(df)
    
    # Filter to examples with valid answers
    df = df[df["primary_answer"].notna() & (df["primary_answer"] != "")]
    
    # Sample examples
    samples = df.sample(n=min(n_examples, len(df)), random_state=seed)
    
    examples = []
    for _, row in samples.iterrows():
        examples.append({
            "question": row["en_question"],
            "answer": row["primary_answer"]
        })
    
    return examples
