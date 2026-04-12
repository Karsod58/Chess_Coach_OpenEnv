"""
server/environment.py — Chess Coach core environment logic.

What happens here:
  1. reset()  → sets up a fresh board, returns initial observation
  2. step()   → receives a CoachAction, runs moonfish analysis,
                calls LLM for explanation, scores the coaching quality
  3. state()  → returns current episode metadata
"""
import os
import chess
from uuid import uuid4
from typing import Optional
from openai import OpenAI
from openenv.core.env_server.interfaces import Environment

from .models import CoachAction, CoachObservation, CoachState
from .graders import grade_task1_best_move, grade_task2_sacrifice_detection, grade_task3_game_review
from .reward_engine import calculate_reward


# ── LLM client (lazy-initialized to avoid startup errors) ───────────────────
_llm: OpenAI | None = None
_MODEL = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")


def _get_llm() -> OpenAI:
    global _llm
    if _llm is None:
        _llm = OpenAI(
            api_key=os.environ.get("HF_TOKEN") or os.environ.get("OPENAI_API_KEY"),
            base_url=os.environ.get("API_BASE_URL", "https://router.huggingface.co/v1"),
        )
    return _llm


class ChessCoachEnvironment(Environment):
    """
    Coaching environment. One episode = one position or one game.
    The LLM agent sends a FEN + context, receives coaching explanation + reward.
    """

    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self):
        self._state = CoachState(episode_id=str(uuid4()))

    # ── OpenEnv required methods ─────────────────────────────────────────────

    def reset(self) -> CoachObservation:
        """Start a new coaching episode from the starting position."""
        self._state = CoachState(episode_id=str(uuid4()))
        starting_fen = chess.STARTING_FEN
        return CoachObservation(
            best_move_uci="e2e4",
            best_move_san="e4",
            engine_score_cp=20.0,
            explanation=(
                "Game ready. Submit a FEN position via step() to receive coaching. "
                "Set player_elo and task in your CoachAction."
            ),
            mistake_detected=False,
            sacrifice_found=False,
            alternative_move=None,
            done=False,
            reward=0.001,
        )

    def step(self, action: CoachAction) -> CoachObservation:
        """
        Process one coaching request.

        Flow:
          1. Parse the FEN position
          2. Get engine best move + score via moonfish
          3. Detect mistake (if move_played is provided)
          4. Detect sacrifice opportunity
          5. Generate LLM explanation
          6. Grade the output and compute reward
          7. Return CoachObservation
        """
        self._state.step_count += 1
        self._state.current_task = action.task
        self._state.player_elo = action.player_elo
        if action.move_played:
            self._state.moves_history.append(action.move_played)

        # ── 1. Parse position ────────────────────────────────────────────────
        try:
            board = chess.Board(action.fen)
        except ValueError:
            return self._error_observation("Invalid FEN string provided.")

        # ── 2. Engine analysis (moonfish) ────────────────────────────────────
        best_uci, score_cp = self._engine_best_move(board)
        try:
            best_san = board.san(chess.Move.from_uci(best_uci))
        except Exception:
            best_san = best_uci

        # ── 3. Mistake detection ─────────────────────────────────────────────
        mistake_detected = False
        alternative_move = None
        if action.move_played:
            try:
                played_board = chess.Board(action.fen)
                played_board.push(chess.Move.from_uci(action.move_played))
                played_score = self._evaluate_position(played_board)
                # >100cp = blunder, >50cp = mistake — we flag >80cp
                cp_loss = abs(score_cp - played_score)
                mistake_detected = cp_loss > 80
                if mistake_detected:
                    alternative_move = best_san
            except Exception:
                pass

        # ── 4. Sacrifice detection ───────────────────────────────────────────
        sacrifice_found = self._detect_sacrifice(board, best_uci)

        # ── 5. LLM explanation ───────────────────────────────────────────────
        explanation = self._generate_explanation(
            fen=action.fen,
            best_move_san=best_san,
            score_cp=score_cp,
            move_played=action.move_played,
            mistake=mistake_detected,
            sacrifice=sacrifice_found,
            task=action.task,
            player_elo=action.player_elo,
            game_moves=action.game_moves,
        )

        # ── 6. Grade and reward ──────────────────────────────────────────────
        if action.task == "explain_best_move":
            grade = grade_task1_best_move(best_uci, score_cp, explanation)
        elif action.task == "sacrifice_detection":
            grade = grade_task2_sacrifice_detection(sacrifice_found, explanation)
        else:  # game_review
            grade = grade_task3_game_review(explanation, action.game_moves or [])

        reward = calculate_reward(
            grade=grade,
            explanation=explanation,
            mistake_detected=mistake_detected,
            task=action.task,
        )
        reward = round(min(0.999, max(0.001, reward)), 4)
        self._state.total_reward += reward

        # Episode ends after 20 steps or on game_review (single-step task)
        done = (
            self._state.step_count >= 20
            or action.task == "game_review"
        )

        return CoachObservation(
            best_move_uci=best_uci,
            best_move_san=best_san,
            engine_score_cp=score_cp,
            explanation=explanation,
            mistake_detected=mistake_detected,
            sacrifice_found=sacrifice_found,
            alternative_move=alternative_move,
            done=done,
            reward=reward,
        )

    @property
    def state(self) -> CoachState:
        return self._state

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _engine_best_move(self, board: chess.Board):
        """Use moonfish to find best move and score the position."""
        try:
            import moonfish
            move = moonfish.search_move(board, depth=4)
            board_after = board.copy()
            board_after.push(move)
            score = moonfish.evaluate(board_after)
            return move.uci(), float(score)
        except Exception:
            # Fallback: pick first legal move
            moves = list(board.legal_moves)
            if moves:
                return moves[0].uci(), 0.001
            return "0000", 0.001

    def _evaluate_position(self, board: chess.Board) -> float:
        """Score a position after a move has been played."""
        try:
            import moonfish
            return float(moonfish.evaluate(board))
        except Exception:
            return 0.001

    def _detect_sacrifice(self, board: chess.Board, best_uci: str) -> bool:
        """
        A sacrifice is when the best move involves giving up material
        for positional/tactical compensation.
        Simple heuristic: best move is a capture and piece given < piece taken.
        """
        try:
            move = chess.Move.from_uci(best_uci)
            if not board.is_capture(move):
                return False
            # Value of piece being captured
            victim = board.piece_at(move.to_square)
            attacker = board.piece_at(move.from_square)
            PIECE_VALUES = {
                chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
                chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0
            }
            if victim and attacker:
                # Sacrifice = we give up something more valuable than we take
                return PIECE_VALUES.get(attacker.piece_type, 0) > \
                       PIECE_VALUES.get(victim.piece_type, 0)
        except Exception:
            pass
        return False

    def _generate_explanation(
        self, fen, best_move_san, score_cp, move_played,
        mistake, sacrifice, task, player_elo, game_moves
    ) -> str:
        """Generate a coaching explanation via the LLM."""

        elo_label = (
            "beginner (use simple language, avoid jargon, focus on 1 idea)"
            if player_elo < 800 else
            "intermediate (mention piece activity and basic tactics)"
            if player_elo < 1400 else
            "advanced (discuss strategic plans, pawn structures, long-term ideas)"
        )

        if task == "game_review" and game_moves:
            moves_str = " ".join(game_moves[:40])  # first 40 moves
            prompt = (
                f"You are a chess coach reviewing a game for a {elo_label} player.\n"
                f"Game moves: {moves_str}\n\n"
                f"Identify the 3 most important mistakes. For each mistake:\n"
                f"1. Which move was wrong and why\n"
                f"2. What the correct move would have been\n"
                f"Keep it to 4-5 sentences total."
            )
        elif task == "sacrifice_detection":
            prompt = (
                f"You are a chess coach for a {elo_label} player.\n"
                f"Position (FEN): {fen}\n"
                f"Engine best move: {best_move_san} (score: {score_cp/100:.1f} pawns)\n"
                f"{'This move IS a tactical sacrifice — explain why giving up material works here.' if sacrifice else 'No sacrifice available — explain the best move instead.'}\n"
                f"Keep it to 2-3 sentences."
            )
        else:  # explain_best_move
            mistake_line = (
                f"The move just played was a mistake. The correct move was {best_move_san}. "
                if mistake else ""
            )
            prompt = (
                f"You are a chess coach for a {elo_label} player.\n"
                f"Position (FEN): {fen}\n"
                f"Engine best move: {best_move_san} (advantage: {score_cp/100:.1f} pawns)\n"
                f"{mistake_line}"
                f"Explain in 2-3 sentences why {best_move_san} is the best move. "
                f"Use language appropriate for the player level."
            )

        try:
            response = _get_llm().chat.completions.create(
                model=_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
                temperature=0.4,
            )
            return (response.choices[0].message.content or "").strip()
        except Exception as e:
            return f"Best move is {best_move_san}. Analysis unavailable: {e}"

    def _error_observation(self, msg: str) -> CoachObservation:
        return CoachObservation(
            best_move_uci="0000",
            best_move_san="--",
            engine_score_cp=0.001,
            explanation=f"Error: {msg}",
            done=True,
            reward=0.001,
        )