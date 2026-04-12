"""
graders.py — Task-specific scoring functions for Chess Coach environment.

Each grader receives raw values (not observation objects) and returns a float in [0.0, 1.0].
"""
import re
import chess


def grade_task1_best_move(
    best_move_uci: str,
    engine_score_cp: float,
    explanation: str,
) -> float:
    score = 0.0

    san_pattern = r'\b([KQRBN]?[a-h]?[1-8]?x?[a-h][1-8][+#=QRBN]?|O-O-O|O-O)\b'
    if re.search(san_pattern, explanation):
        score += 0.5

    if best_move_uci and best_move_uci != "0000" and best_move_uci[:4] in explanation:
        score += 0.3

    if engine_score_cp > 50:
        score += 0.2
    elif engine_score_cp > 0:
        score += 0.1

    return round(min(0.999, max(0.001, score)), 4)


def grade_task2_sacrifice_detection(
    sacrifice_actually_exists: bool,
    explanation: str,
) -> float:
    sacrifice_keywords = [
        "sacrifice", "give up", "exchange", "material for",
        "tempo", "expose the king", "open the file", "gambit"
    ]
    mentions_sacrifice = any(kw in explanation.lower() for kw in sacrifice_keywords)

    if sacrifice_actually_exists and mentions_sacrifice:
        return 0.999
    elif sacrifice_actually_exists and not mentions_sacrifice:
        return 0.001
    elif not sacrifice_actually_exists and not mentions_sacrifice:
        return 0.8
    else:
        return 0.2


def grade_task3_game_review(
    explanation: str,
    game_moves: list,
) -> float:
    if not explanation or not explanation.strip():
        return 0.001

    mentioned = sum(1 for move in game_moves if move in explanation)
    base_score = min(0.6, mentioned / max(len(game_moves), 1) * 3)

    review_keywords = ["mistake", "blunder", "inaccuracy", "better", "instead", "should have"]
    keyword_hits = sum(1 for kw in review_keywords if kw in explanation.lower())
    keyword_bonus = min(0.3, keyword_hits * 0.05)

    san_pattern = r'\b([KQRBN]?[a-h]?[1-8]?x?[a-h][1-8][+#=QRBN]?|O-O-O|O-O)\b'
    san_count = len(re.findall(san_pattern, explanation))
    specificity_bonus = min(0.1, san_count * 0.02)

    return round(min(0.999, max(0.001, base_score + keyword_bonus + specificity_bonus)), 4)


def _get_piece_value(board: chess.Board, square: int) -> int:
    piece = board.piece_at(square)
    values = {
        chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
        chess.ROOK: 500, chess.QUEEN: 900
    }
    return values.get(piece.piece_type, 0) if piece else 0
