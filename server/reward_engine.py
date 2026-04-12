"""
reward_engine.py — Shaped reward function for Chess Coach.

Design goals:
  - Dense signal (not just binary win/loss)
  - Penalise refusals and empty responses
  - Reward causal reasoning, not just length
  - Per-task adjustments
"""


def calculate_reward(
    grade: float,
    explanation: str,
    mistake_detected: bool,
    task: str,
) -> float:
    """
    Compute per-step reward in [0.0, 1.0].

    Parameters
    ----------
    grade           : float  Task grader score (0.0–1.0)
    explanation     : str    LLM-generated coaching text
    mistake_detected: bool   Whether the agent flagged a mistake
    task            : str    Which task was being graded

    Returns
    -------
    float: reward in [0.0, 1.0]
    """
    reward = 0.001

    # ── Base: grader score (60% weight) ─────────────────────────────────────
    reward += grade * 0.60

    # ── Explanation quality signals (30% total) ──────────────────────────────
    words = explanation.split()
    word_count = len(words)

    # Length appropriate for task
    if task == "game_review":
        length_ok = 80 <= word_count <= 300
    else:
        length_ok = 15 <= word_count <= 120

    if length_ok:
        reward += 0.10

    # Causal reasoning present
    causal_words = [
        "because", "since", "allows", "prevents", "threatens",
        "controls", "forces", "activates", "improves", "enables"
    ]
    has_causal = any(w in explanation.lower() for w in causal_words)
    if has_causal:
        reward += 0.10

    # Concrete move mentioned (shows agent understands the position)
    import re
    san_pattern = r'\b([KQRBN]?[a-h]?[1-8]?x?[a-h][1-8][+#=QRBN]?|O-O-O|O-O)\b'
    if re.search(san_pattern, explanation):
        reward += 0.10

    # ── Bonus signals (10% total) ────────────────────────────────────────────

    # Mistake detection bonus
    if mistake_detected and "mistake" in explanation.lower():
        reward += 0.05

    # Task-specific bonuses
    if task == "sacrifice_detection" and "sacrifice" in explanation.lower():
        reward += 0.05
    elif task == "game_review" and "improve" in explanation.lower():
        reward += 0.05

    # ── Penalties ────────────────────────────────────────────────────────────

    # Refusal
    refusal_phrases = [
        "i cannot", "i'm unable", "as an ai", "i don't have access",
        "i'm not able", "cannot provide"
    ]
    if any(p in explanation.lower() for p in refusal_phrases):
        reward -= 0.50

    # Too short / unhelpful
    if word_count < 5:
        reward -= 0.40

    # Repetitive (same sentence repeated)
    sentences = [s.strip() for s in explanation.split('.') if s.strip()]
    unique_sentences = set(s.lower() for s in sentences)
    if len(sentences) > 1 and len(unique_sentences) < len(sentences) * 0.7:
        reward -= 0.20

    # Starts with generic filler (doesn't add value)
    filler_starts = ["great question", "certainly", "of course", "sure,"]
    if any(explanation.lower().startswith(f) for f in filler_starts):
        reward -= 0.05

    return round(min(0.999, max(0.001, reward)), 4)