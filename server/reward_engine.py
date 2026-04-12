"""
reward_engine.py — Shaped reward function for Chess Coach.
"""
import re


def calculate_reward(
    grade: float,
    explanation: str,
    mistake_detected: bool,
    task: str,
) -> float:
    reward = 0.0

    reward += grade * 0.60

    words = explanation.split()
    word_count = len(words)

    if task == "game_review":
        length_ok = 80 <= word_count <= 300
    else:
        length_ok = 15 <= word_count <= 120

    if length_ok:
        reward += 0.10

    causal_words = [
        "because", "since", "allows", "prevents", "threatens",
        "controls", "forces", "activates", "improves", "enables"
    ]
    if any(w in explanation.lower() for w in causal_words):
        reward += 0.10

    san_pattern = r'\b([KQRBN]?[a-h]?[1-8]?x?[a-h][1-8][+#=QRBN]?|O-O-O|O-O)\b'
    if re.search(san_pattern, explanation):
        reward += 0.10

    if mistake_detected and "mistake" in explanation.lower():
        reward += 0.05

    if task == "sacrifice_detection" and "sacrifice" in explanation.lower():
        reward += 0.05
    elif task == "game_review" and "improve" in explanation.lower():
        reward += 0.05

    refusal_phrases = [
        "i cannot", "i'm unable", "as an ai", "i don't have access",
        "i'm not able", "cannot provide"
    ]
    if any(p in explanation.lower() for p in refusal_phrases):
        reward -= 0.50

    if word_count < 5:
        reward -= 0.40

    sentences = [s.strip() for s in explanation.split('.') if s.strip()]
    unique_sentences = set(s.lower() for s in sentences)
    if len(sentences) > 1 and len(unique_sentences) < len(sentences) * 0.7:
        reward -= 0.20

    filler_starts = ["great question", "certainly", "of course", "sure,"]
    if any(explanation.lower().startswith(f) for f in filler_starts):
        reward -= 0.05

    return round(min(0.999, max(0.001, reward)), 4)
