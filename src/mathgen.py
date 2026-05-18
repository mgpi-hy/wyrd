"""
Synthetic math data generator for chain-of-thought arithmetic training.

Produces verified, formatted problems across five types:
  1. Addition chains (multi-step with explicit carries)
  2. Multiplication (step-by-step)
  3. Multi-step arithmetic (2-4 operations)
  4. Linear equation solving
  5. Modular arithmetic

All answers are computed programmatically before formatting.
No external dependencies beyond Python stdlib.

Usage:
    python mathgen.py --n 10000 --difficulty 3 --seed 42 --output data/math_train.txt
    python mathgen.py --n 1000  --difficulty 3 --seed 43 --output data/math_val.txt
"""

import random
import argparse
from pathlib import Path


# ---------------------------------------------------------------------------
# Number ranges per difficulty (1-5)
# ---------------------------------------------------------------------------

DIFFICULTY_RANGES = {
    1: {"small": (1, 9),   "medium": (10, 99)},
    2: {"small": (1, 19),  "medium": (10, 199)},
    3: {"small": (2, 49),  "medium": (50, 999)},
    4: {"small": (2, 99),  "medium": (100, 9999)},
    5: {"small": (2, 199), "medium": (1000, 99999)},
}

def _get_difficulty_range(d):
    """Get number ranges for any difficulty level, extending beyond 1-5."""
    if d in DIFFICULTY_RANGES:
        return DIFFICULTY_RANGES[d]
    scale = 2 ** (d - 5)
    return {
        "small": (2, 199 * scale),
        "medium": (1000 * scale, 99999 * scale),
    }

# Default mix weights across 5 problem types
DEFAULT_MIX = {
    "addition":     0.25,
    "multiply":     0.20,
    "multistep":    0.25,
    "equation":     0.15,
    "modular":      0.15,
}


# ---------------------------------------------------------------------------
# Problem generators
# Each returns a single formatted string with embedded chain-of-thought.
# ---------------------------------------------------------------------------

def gen_addition(rng: random.Random, difficulty: int) -> str:
    """Multi-operand addition with intermediate totals shown."""
    ranges = _get_difficulty_range(difficulty)
    # More terms at higher difficulty
    n_terms = rng.randint(2, min(2 + difficulty, 5))

    if n_terms == 2:
        a = rng.randint(*ranges["medium"])
        b = rng.randint(*ranges["medium"])
        result = a + b
        return f"Calculate {a} + {b}. {a} + {b} = {result}. Answer: {result}"

    # 3+ terms: show running total
    terms = [rng.randint(*ranges["medium"]) for _ in range(n_terms)]
    expr = " + ".join(str(t) for t in terms)
    steps = []
    running = terms[0]
    for i in range(1, len(terms)):
        prev = running
        running += terms[i]
        steps.append(f"Step {i}: {prev} + {terms[i]} = {running}.")
    steps_str = " ".join(steps)
    return f"Calculate {expr}. {steps_str} Answer: {running}"


def gen_multiply(rng: random.Random, difficulty: int) -> str:
    """Single multiplication with the intermediate product shown."""
    ranges = _get_difficulty_range(difficulty)
    # Keep factors manageable: one small, one scaled to difficulty
    a = rng.randint(*ranges["small"])
    if difficulty <= 2:
        b = rng.randint(1, 9)
    elif difficulty == 3:
        b = rng.randint(1, 19)
    else:
        b = rng.randint(*ranges["small"])

    result = a * b
    return f"Calculate {a} * {b}. {a} * {b} = {result}. Answer: {result}"


def _apply_op(a: int, op: str, b: int) -> int:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    raise ValueError(f"unknown op: {op}")


def gen_multistep(rng: random.Random, difficulty: int) -> str:
    """Chain of 2-4 arithmetic operations with per-step annotation."""
    ranges = _get_difficulty_range(difficulty)
    n_ops = rng.randint(2, min(2 + difficulty // 2, 4))

    # Build operands and operators
    operands = [rng.randint(*ranges["small"]) for _ in range(n_ops + 1)]
    ops = [rng.choice(["+", "-", "*"]) for _ in range(n_ops)]

    # Avoid negative intermediate results by flipping subtraction direction.
    # Track the effective operators so the expression string matches the steps.
    effective_ops = []
    steps = []
    running = operands[0]
    for i, (op, b) in enumerate(zip(ops, operands[1:])):
        if op == "-" and b > running:
            op = "+"
        effective_ops.append(op)
        result = _apply_op(running, op, b)
        steps.append(f"Step {i + 1}: {running} {op} {b} = {result}.")
        running = result

    # Build the expression string (left-to-right, no parens for clarity)
    expr_parts = [str(operands[0])]
    for op, val in zip(effective_ops, operands[1:]):
        expr_parts.append(op)
        expr_parts.append(str(val))
    expr = " ".join(expr_parts)

    steps_str = " ".join(steps)
    return f"Calculate {expr}. {steps_str} Answer: {running}"


def gen_equation(rng: random.Random, difficulty: int) -> str:
    """Linear equation ax + b = c with integer solution."""
    # Choose coefficient and solution so answer is always a positive integer
    a = rng.randint(1, 5 + difficulty)
    x = rng.randint(1, 10 + difficulty * 5)
    b = rng.randint(0, 20 + difficulty * 10)
    c = a * x + b

    # Format: ax + b = c  ->  ax = c - b  ->  x = (c - b) / a
    if b == 0:
        problem = f"Solve: {a}x = {c}."
        step1 = f"x = {c} / {a}."
    else:
        problem = f"Solve: {a}x + {b} = {c}."
        step1 = f"{a}x = {c} - {b}. {a}x = {c - b}."

    return f"{problem} {step1} x = {x}. Answer: {x}"


def gen_modular(rng: random.Random, difficulty: int) -> str:
    """a mod b, shown as a = q * b + r."""
    ranges = _get_difficulty_range(difficulty)
    b = rng.randint(2, 10 + difficulty * 5)
    # Pick quotient so dividend is reasonably sized
    max_q = max(1, ranges["medium"][1] // b)
    q = rng.randint(0, max_q)
    r = rng.randint(0, b - 1)
    a = q * b + r

    return f"Calculate {a} mod {b}. {a} = {q} * {b} + {r}. Answer: {r}"


# ---------------------------------------------------------------------------
# Dispatch table
# ---------------------------------------------------------------------------

GENERATORS = {
    "addition":  gen_addition,
    "multiply":  gen_multiply,
    "multistep": gen_multistep,
    "equation":  gen_equation,
    "modular":   gen_modular,
}


# ---------------------------------------------------------------------------
# Core generation API
# ---------------------------------------------------------------------------

def generate_one(rng: random.Random, difficulty: int, mix: dict = None) -> str:
    """Generate a single problem string."""
    if mix is None:
        mix = DEFAULT_MIX
    problem_type = rng.choices(list(mix.keys()), weights=list(mix.values()), k=1)[0]
    return GENERATORS[problem_type](rng, difficulty)


def generate_dataset(
    n_problems: int,
    difficulty: int,
    seed: int,
    mix: dict = None,
) -> list:
    """
    Generate n_problems problems at a given difficulty level.

    Args:
        n_problems: number of problems to produce
        difficulty:  1 (easy) to 5 (hard), controls number ranges
        seed:        random seed for reproducibility
        mix:         dict mapping problem type to weight; defaults to DEFAULT_MIX

    Returns:
        list of strings, one problem per entry
    """
    if difficulty < 1:
        raise ValueError(f"difficulty must be >= 1, got {difficulty}")
    if mix is None:
        mix = DEFAULT_MIX

    rng = random.Random(seed)
    return [generate_one(rng, difficulty, mix) for _ in range(n_problems)]


# ---------------------------------------------------------------------------
# Curriculum helper
# ---------------------------------------------------------------------------

def generate_curriculum(n_per_level: int, difficulty: int, seed: int) -> list:
    """
    Generate n_per_level problems at the given difficulty.

    Wrapper around generate_dataset to match the curriculum interface:
    caller supplies difficulty 1-5 explicitly and gets a flat list back.
    """
    return generate_dataset(n_per_level, difficulty, seed)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Synthetic math chain-of-thought data generator")
    p.add_argument("--n", type=int, default=10000, help="Number of problems to generate")
    p.add_argument("--difficulty", type=int, default=3, choices=range(1, 6),
                   help="Difficulty level 1-5 (controls number ranges)")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--output", type=str, default=None,
                   help="Output file path (default: print to stdout)")
    args = p.parse_args()

    problems = generate_dataset(args.n, args.difficulty, args.seed)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for prob in problems:
                f.write(prob + "\n")
        print(f"Wrote {len(problems):,} problems to {out_path}")
    else:
        for prob in problems:
            print(prob)


if __name__ == "__main__":
    main()
