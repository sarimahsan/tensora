"""Dataset loading, templating, and tokenization utilities."""

from __future__ import annotations

from typing import Any, Callable

from tputune.data.packer import TokenizedExample, create_packed_batches, PackedBatch


def format_instruction_prompt(
    instruction: str,
    input_text: str = "",
) -> str:
    """Format an instruction and optional context into a standard prompt."""
    if input_text:
        return f"Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.\n\n### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
    return f"Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{instruction}\n\n### Response:\n"


def tokenize_pairs(
    pairs: list[tuple[str, str]],
    tokenizer: Any,
    *,
    eos_token: str = "<|im_end|>",
) -> list[TokenizedExample]:
    """Tokenize a list of (prompt_text, completion_text) string pairs.

    Appends the EOS token to completion so the model learns when to finish.
    """
    tokenized: list[TokenizedExample] = []
    eos_suffix = eos_token if eos_token else getattr(tokenizer, "eos_token", "")

    for prompt, completion in pairs:
        full_completion = completion + eos_suffix
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        c_ids = tokenizer.encode(full_completion, add_special_tokens=False)
        tokenized.append(TokenizedExample(prompt_ids=p_ids, completion_ids=c_ids))

    return tokenized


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

