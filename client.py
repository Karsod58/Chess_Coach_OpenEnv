# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Chess Coach Env Environment Client."""

from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

from .server.models import CoachAction, CoachObservation


class ChessCoachEnv(
    EnvClient[CoachAction, CoachObservation, State]
):
    """
    Client for the Chess Coach environment.

    Maintains a persistent WebSocket connection to the environment server,
    enabling efficient multi-step interactions with lower latency.

    Example:
        >>> with ChessCoachEnv(base_url="http://localhost:7860") as client:
        ...     result = client.reset()
        ...     result = client.step(CoachAction(
        ...         fen="rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        ...         task="explain_best_move",
        ...         player_elo=800,
        ...     ))
        ...     print(result.observation.explanation)
    """

    def _step_payload(self, action: CoachAction) -> Dict:
        """Convert CoachAction to JSON payload for the step message."""
        payload = {
            "fen": action.fen,
            "player_elo": action.player_elo,
            "task": action.task,
        }
        if action.move_played is not None:
            payload["move_played"] = action.move_played
        if action.game_moves is not None:
            payload["game_moves"] = action.game_moves
        return payload

    def _parse_result(self, payload: Dict) -> StepResult[CoachObservation]:
        """Parse server response into StepResult[CoachObservation]."""
        obs_data = payload.get("observation", {})
        observation = CoachObservation(
            best_move_uci=obs_data.get("best_move_uci", "0000"),
            best_move_san=obs_data.get("best_move_san", "--"),
            engine_score_cp=obs_data.get("engine_score_cp", 0.001),
            explanation=obs_data.get("explanation", ""),
            mistake_detected=obs_data.get("mistake_detected", False),
            sacrifice_found=obs_data.get("sacrifice_found", False),
            alternative_move=obs_data.get("alternative_move"),
            done=payload.get("done", False),
            reward=payload.get("reward", 0.001),
        )
        return StepResult(
            observation=observation,
            reward=payload.get("reward", 0.001),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict) -> State:
        """Parse server response into State object."""
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )
