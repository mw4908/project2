"""Prompt, answer parser, and reward shared by training and inference."""

import re

INVALID = -999999


def parse_answer(text):
    """Extract a single signed integer from the final nonempty line."""
    # Reject duplicate markers even when the final line would otherwise parse.
    if len(re.findall(r"(?im)^\s*FINAL\s*:", text)) != 1:
        return INVALID

    final_line = text.strip().splitlines()[-1].strip()
    match = re.fullmatch(r"FINAL:\s*([+-]?[0-9]{1,6})", final_line, re.I)
    if not match:
        return INVALID
    return int(match.group(1))


def arithmetic_reward(completions, answer, **kwargs):
    """Reward exact answers and give partial credit for valid formatting."""
    # TRL returns message lists for chat prompts and strings for plain prompts.
    rewards = []
    for completion, expected in zip(completions, answer):
        text = completion[0]["content"] if isinstance(completion, list) else completion
        prediction = parse_answer(text)
        if prediction == int(expected):
            rewards.append(1.0)
        elif prediction != INVALID:
            rewards.append(0.1)
        else:
            rewards.append(0.0)
    return rewards


def messages(expression):
    return [
        {
            "role": "user",
            "content": (
                f"Calculate {expression}. Use standard order of operations. "
                "Show brief working if helpful. End with a separate line FINAL: "
                "followed by the integer answer. For example: FINAL: 42"
            ),
        }
    ]


if __name__ == "__main__":
    assert parse_answer("Working: 5 + 2 = 7\nFINAL: 7") == 7
    assert parse_answer("FINAL: -12") == -12
    for text in ("7", "FINAL: 7\nFINAL: 8", "FINAL: 7.0", "FINAL: 7\nextra", ""):
        assert parse_answer(text) == INVALID
    assert arithmetic_reward(["FINAL: 7", "FINAL: 8", "7"], [7, 7, 7]) == [1.0, 0.1, 0.0]
    print("Parser and reward tests passed.")
