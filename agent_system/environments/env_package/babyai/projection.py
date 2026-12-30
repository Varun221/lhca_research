import re
from typing import List, Optional


def _extract_action(text: str) -> Optional[str]:
    text = text.strip()

    text = re.sub(r'<\|im_start\|>assistant\s*\n?', '', text, flags=re.IGNORECASE)
    text = re.sub(r'<\|im_end\|>', '', text)
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)

    action_matches = re.findall(r'\[\[\s*(.*?)\s*\]\]', text, re.DOTALL)
    if action_matches:
        action = action_matches[-1].strip()
        action = " ".join(action.split())
        if action:
            return action.lower()

    action_match = re.search(r'<action>(.*?)</action>', text, re.DOTALL)
    if action_match:
        return action_match.group(1).strip().lower()

    action_line = re.search(r'Action:\s*(.+?)(?:\n|$)', text, re.IGNORECASE)
    if action_line:
        action = action_line.group(1).strip()
        action = re.sub(r'^\[\[\s*|\s*\]\]$', '', action)
        if action:
            return action.lower()

    lines = text.strip().split('\n')
    for line in reversed(lines):
        line = line.strip().lower()
        if line and len(line) < 100:
            if any(keyword in line for keyword in [
                'turn', 'move', 'pickup', 'drop', 'toggle',
                'go to', 'go through', 'check'
            ]):
                return line

    return None


def babyai_projection(actions: List[str]):
    """Extract a BabyAI high-level action string from each model output.

    actions: list of raw model text outputs.
    Returns (action_strings, valids). Each action string is passed to BabyAI.step,
    which validates and expands it into low-level primitives. A failed extraction
    yields "" (the env treats it as an invalid no-op) and valids[i]=0.
    """
    valids = [0] * len(actions)

    for i in range(len(actions)):
        extracted = _extract_action(actions[i])
        if extracted:
            actions[i] = extracted
            valids[i] = 1
        else:
            actions[i] = ""
            valids[i] = 0

    return actions, valids
