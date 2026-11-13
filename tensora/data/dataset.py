"""Dataset loading, templating, and tokenization utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Sequence

from tensora.data.packer import TokenizedExample, create_packed_batches, PackedBatch


def format_instruction_prompt(
    instruction: str,
    input_text: str = "",
) -> str:
    """Format an instruction and optional context into a standard prompt."""
    if input_text:
        return (
            f"Below is an instruction that describes a task, paired with an input that provides further context. "
            f"Write a response that appropriately completes the request.\n\n"
            f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
        )
    return (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request.\n\n"
        f"### Instruction:\n{instruction}\n\n### Response:\n"
    )


def format_chatml_prompt(messages: list[dict[str, str]]) -> tuple[str, str]:
    """Format a list of ChatML messages into (prompt, target_assistant_reply)."""
    last_assistant_idx = -1
    for i in range(len(messages) - 1, -1, -1):
        role = messages[i].get("role", messages[i].get("from", ""))
        if role in ("assistant", "gpt"):
            last_assistant_idx = i
            break

    if last_assistant_idx == -1:
        prompt_parts = []
        for msg in messages:
            role = msg.get("role", msg.get("from", "user"))
            content = msg.get("content", msg.get("value", ""))
            prompt_parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
        prompt_parts.append("<|im_start|>assistant\n")
        return "\n".join(prompt_parts), ""

    prompt_parts = []
    for msg in messages[:last_assistant_idx]:
        role = msg.get("role", msg.get("from", "user"))
        content = msg.get("content", msg.get("value", ""))
        prompt_parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    prompt_parts.append("<|im_start|>assistant\n")

    completion = str(
        messages[last_assistant_idx].get(
            "content", messages[last_assistant_idx].get("value", "")
        )
    )
    return "\n".join(prompt_parts), completion


def format_example_to_pair(row: dict[str, Any]) -> tuple[str, str] | None:
    """Extract and format a (prompt, completion) tuple from any common dataset schema."""
    # 1. ChatML / Conversation format
    if "messages" in row and isinstance(row["messages"], list):
        return format_chatml_prompt(row["messages"])
    if "conversations" in row and isinstance(row["conversations"], list):
        return format_chatml_prompt(row["conversations"])

    # 2. Alpaca / Instruction format
    if "instruction" in row:
        instruction = str(row["instruction"]).strip()
        inp = str(row.get("input", "")).strip()
        completion = str(row.get("output", row.get("response", ""))).strip()
        if instruction and completion:
            return format_instruction_prompt(instruction, inp), completion

    # 3. Text-to-SQL / QA format (question, context, answer)
    if "question" in row and ("answer" in row or "response" in row):
        question = str(row["question"]).strip()
        context = str(row.get("context", "")).strip()
        completion = str(row.get("answer", row.get("response", ""))).strip()
        if question and completion:
            return format_instruction_prompt(question, context), completion

    # 4. Explicit Prompt-Completion format
    if "prompt" in row and "completion" in row:
        return str(row["prompt"]), str(row["completion"])

    # 5. Input-Output format
    if "input" in row and "output" in row:
        return format_instruction_prompt(str(row["input"]).strip()), str(row["output"]).strip()

    # 6. Raw text format
    if "text" in row:
        text = str(row["text"]).strip()
        if "\n\n### Response:\n" in text:
            parts = text.split("\n\n### Response:\n", 1)
            return parts[0] + "\n\n### Response:\n", parts[1]
        return "", text

    return None


def tokenize_pairs(
    pairs: list[tuple[str, str]],
    tokenizer: Any,
    *,
    eos_token: str | None = None,
) -> list[TokenizedExample]:
    """Tokenize a list of (prompt_text, completion_text) string pairs.

    Appends the tokenizer's EOS token to completion so the model learns when to finish.
    """
    tokenized: list[TokenizedExample] = []
    eos_suffix = eos_token if eos_token is not None else (getattr(tokenizer, "eos_token", None) or "")

    for prompt, completion in pairs:
        full_completion = completion + eos_suffix
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        c_ids = tokenizer.encode(full_completion, add_special_tokens=False)
        tokenized.append(TokenizedExample(prompt_ids=p_ids, completion_ids=c_ids))

    return tokenized


def get_demo_alpaca_dataset() -> list[tuple[str, str]]:
    """Small sample of general instruction-tuning pairs for unit tests, demos, and offline mode."""
    return [
        (
            format_instruction_prompt("Explain the concept of entropy in information theory."),
            "Entropy in information theory measures the average level of uncertainty, surprise, or information inherent in the possible outcomes of a random variable.",
        ),
        (
            format_instruction_prompt(
                "Write a Python function to reverse a linked list.",
                "def reverse_list(head):",
            ),
            "def reverse_list(head):\n    prev = None\n    current = head\n    while current:\n        next_node = current.next\n        current.next = prev\n        prev = current\n        current = next_node\n    return prev",
        ),
        (
            format_instruction_prompt("Summarize the main benefit of Low-Rank Adaptation (LoRA)."),
            "LoRA freezes the pre-trained model weights and injects trainable rank decomposition matrices into each layer, dramatically reducing the number of trainable parameters and memory required for fine-tuning.",
        ),
        (
            format_instruction_prompt("Solve the math equation for x: 3x + 15 = 42."),
            "Subtract 15 from both sides: 3x = 27. Divide both sides by 3: x = 9.",
        ),
        (
            format_instruction_prompt("Identify the capital city of Australia."),
            "The capital city of Australia is Canberra.",
        ),
    ]


def get_demo_sql_dataset() -> list[tuple[str, str]]:
    """Small sample of Text-to-SQL prompt-completion pairs for unit tests and demos."""
    return [
        (
            format_instruction_prompt(
                "Write an SQL query to find all employees with a salary greater than 80000.",
                "Table schema: employees(id, name, department, salary)",
            ),
            "SELECT * FROM employees WHERE salary > 80000;",
        ),
        (
            format_instruction_prompt(
                "List the department names and the count of employees in each department.",
                "Table schema: employees(id, name, department, salary)",
            ),
            "SELECT department, COUNT(*) FROM employees GROUP BY department;",
        ),
        (
            format_instruction_prompt(
                "Find the customer with the highest total order amount.",
                "Table schema: orders(order_id, customer_id, amount)",
            ),
            "SELECT customer_id, SUM(amount) AS total_spent FROM orders GROUP BY customer_id ORDER BY total_spent DESC LIMIT 1;",
        ),
        (
            format_instruction_prompt(
                "Get the average salary of employees in the Engineering department.",
                "Table schema: employees(id, name, department, salary)",
            ),
            "SELECT AVG(salary) FROM employees WHERE department = 'Engineering';",
        ),
        (
            format_instruction_prompt(
                "Find all products that are currently out of stock.",
                "Table schema: products(product_id, name, stock_quantity, price)",
            ),
            "SELECT * FROM products WHERE stock_quantity = 0;",
        ),
    ]


def load_sql_dataset(
    max_samples: int = 1000,
    dataset_name: str = "b-mc2/sql-create-context",
) -> list[tuple[str, str]]:
    """Load real instruction-tuning Text-to-SQL prompt-completion pairs.

    Streams from Hugging Face `datasets` if available, otherwise falls back
    to `get_demo_sql_dataset`.
    """
    try:
        from datasets import load_dataset

        ds = load_dataset(dataset_name, split="train", streaming=True)
        pairs: list[tuple[str, str]] = []
        for i, row in enumerate(ds):
            if i >= max_samples:
                break
            # Format according to sql-create-context fields
            question = row.get("question", row.get("instruction", ""))
            context = row.get("context", row.get("input", ""))
            answer = row.get("answer", row.get("response", ""))
            prompt = format_instruction_prompt(question, context)
            pairs.append((prompt, answer))
        if pairs:
            return pairs
    except Exception as e:
        print(f"[Notice] Could not stream from '{dataset_name}' ({e}); using expanded demo dataset.")

    # Fallback: repeat demo dataset to requested sample count
    base = get_demo_sql_dataset()
    expanded = []
    while len(expanded) < max_samples:
        expanded.extend(base)
    return expanded[:max_samples]


def load_finetune_dataset(
    dataset_name_or_path: str = "alpaca",
    max_samples: int = 1000,
) -> list[tuple[str, str]]:
    """Load instruction-tuning pairs from Hugging Face, presets, or local JSON/JSONL files."""
    # 1. Local JSONL or JSON file
    path = Path(dataset_name_or_path)
    if path.is_file():
        pairs: list[tuple[str, str]] = []
        if path.suffix.lower() == ".jsonl":
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if len(pairs) >= max_samples:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                        p = format_example_to_pair(row)
                        if p:
                            pairs.append(p)
                    except Exception:
                        continue
        elif path.suffix.lower() == ".json":
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    for row in data:
                        if len(pairs) >= max_samples:
                            break
                        if isinstance(row, dict):
                            p = format_example_to_pair(row)
                            if p:
                                pairs.append(p)
        if pairs:
            print(f"[tensora] Loaded {len(pairs)} samples from local file: {path}")
            return pairs

    # 2. Presets
    alias = dataset_name_or_path.lower().strip()
    hf_target = dataset_name_or_path
    if alias in ("sql", "text2sql", "spider"):
        return load_sql_dataset(max_samples=max_samples)
    elif alias in ("alpaca", "general", "instruction"):
        hf_target = "yahma/alpaca-cleaned"
    elif alias in ("gsm8k", "math"):
        hf_target = "openai/gsm8k"

    # 3. Stream from Hugging Face
    try:
        from datasets import load_dataset

        load_kwargs: dict[str, Any] = {"streaming": True}
        if hf_target == "openai/gsm8k":
            load_kwargs["name"] = "main"

        ds = load_dataset(hf_target, split="train", **load_kwargs)
        pairs: list[tuple[str, str]] = []
        for i, row in enumerate(ds):
            if len(pairs) >= max_samples:
                break
            p = format_example_to_pair(row)
            if p:
                pairs.append(p)
        if pairs:
            return pairs
    except Exception as e:
        print(f"[Notice] Could not stream from '{dataset_name_or_path}' ({e}); using expanded demo dataset.")

    # 4. Offline demo fallback
    base = get_demo_alpaca_dataset()
    expanded = []
    while len(expanded) < max_samples:
        expanded.extend(base)
    return expanded[:max_samples]


__all__ = [
    "format_chatml_prompt",
    "format_example_to_pair",
    "format_instruction_prompt",
    "get_demo_alpaca_dataset",
    "get_demo_sql_dataset",
    "load_finetune_dataset",
    "load_sql_dataset",
    "tokenize_pairs",
]
