"""
models.py — Typed contracts for Chess Coach environment.
All actions, observations, and state are Pydantic models.
"""
from typing import Optional, List
from pydantic import Field
from openenv.core.env_server.types import Action, Observation, State


class CoachAction(Action):
    """What the LLM agent sends to the environment each step."""

    fen: str = Field(
        ...,
        description="Board position in FEN notation. e.g. 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1'"
    )
    move_played: Optional[str] = Field(
        default=None,
        description="The move just played in UCI format (e.g. 'e2e4'). None on first step."
    )
    player_elo: int = Field(
        default=800,
        description="Player's approximate skill level (400–2000). Controls coaching depth."
    )
    task: str = Field(
        default="explain_best_move",
        description="Which task to run: 'explain_best_move' | 'sacrifice_detection' | 'game_review'"
    )
    game_moves: Optional[List[str]] = Field(
        default=None,
        description="Full game move list in SAN notation. Required for game_review task."
    )


class CoachObservation(Observation):
    """What the environment returns after each step."""

    best_move_uci: str = Field(
        ...,
        description="Engine's top move in UCI format e.g. 'g1f3'"
    )
    best_move_san: str = Field(
        ...,
        description="Engine's top move in readable SAN notation e.g. 'Nf3'"
    )
    engine_score_cp: float = Field(
        ...,
        description="Position evaluation in centipawns from White's perspective. Positive = White advantage."
    )
    explanation: str = Field(
        ...,
        description="LLM-generated coaching explanation adapted to player's Elo level."
    )
    mistake_detected: bool = Field(
        default=False,
        description="True if the move_played was a significant mistake (>100cp loss)."
    )
    sacrifice_found: bool = Field(
        default=False,
        description="True if a tactical sacrifice opportunity exists in the position."
    )
    alternative_move: Optional[str] = Field(
        default=None,
        description="Better move in SAN notation when a mistake was made."
    )
    done: bool = Field(default=False)
    reward: float = Field(default=0.001)


class CoachState(State):
    """Episode metadata tracked across steps."""

    episode_id: str
    step_count: int = 0
    current_task: str = "explain_best_move"
    player_elo: int = 800
    moves_history: List[str] = Field(default_factory=list)
    total_reward: float = 0.001