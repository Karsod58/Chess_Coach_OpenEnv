"""
server/app.py — FastAPI server for Chess Coach environment.

Exposes:
  - Standard OpenEnv endpoints: /reset, /step, /state, /ws
  - Hackathon required extras: /tasks, /grader, /baseline
  - Built-in web UI at /web (from openenv-core)
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from the project root (one level up from this server/ directory)
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from openenv.core.env_server import create_app
from .chess_coach_env import ChessCoachEnvironment
from .models import CoachAction, CoachObservation

# Create the standard OpenEnv app
app = create_app(
    env=ChessCoachEnvironment,
    action_cls=CoachAction,
    observation_cls=CoachObservation,
    max_concurrent_envs=64,   # supports parallel GRPO training
)

# ── Extra hackathon-required endpoints ──────────────────────────────────────
from fastapi import Request
from fastapi.responses import JSONResponse

TASKS = [
    {
        "id": "explain_best_move",
        "difficulty": "easy",
        "description": "Identify and explain the best move in a given chess position.",
        "action_schema": {
            "fen": "string — board position in FEN notation",
            "task": "string — 'explain_best_move'",
            "player_elo": "integer — player skill level (400–2000)",
            "move_played": "string|null — last move in UCI format (optional)",
        },
        "score_range": [0.0, 1.0],
    },
    {
        "id": "sacrifice_detection",
        "difficulty": "medium",
        "description": "Detect a tactical sacrifice opportunity and explain the compensation.",
        "action_schema": {
            "fen": "string — board position containing a sacrifice opportunity",
            "task": "string — 'sacrifice_detection'",
            "player_elo": "integer — player skill level (400–2000)",
        },
        "score_range": [0.0, 1.0],
    },
    {
        "id": "game_review",
        "difficulty": "hard",
        "description": "Analyse a full game and identify the 3 key mistakes with alternatives.",
        "action_schema": {
            "fen": "string — final position FEN",
            "task": "string — 'game_review'",
            "player_elo": "integer — player skill level (400–2000)",
            "game_moves": "list[string] — full game in SAN notation",
        },
        "score_range": [0.0, 1.0],
    },
]


@app.get("/")
async def root():
    """Health check / root endpoint."""
    return JSONResponse({"status": "ok", "env": "chess-coach-env", "version": "1.0.0"})


@app.get("/tasks")
async def get_tasks():
    """Returns the list of tasks and action schemas. Required by hackathon spec."""
    return JSONResponse({"tasks": TASKS})


@app.post("/grader")
async def run_grader(request: Request):
    """
    Score a completed coaching observation.
    Body: { "task": "...", "observation": {...}, "ground_truth": {...} }
    """
    from .graders import (
        grade_task1_best_move,
        grade_task2_sacrifice_detection as grade_task2_sacrifice,
        grade_task3_game_review,
    )
    body = await request.json()
    task = body.get("task", "explain_best_move")
    obs = body.get("observation", {})
    gt = body.get("ground_truth", {})

    if task == "explain_best_move":
        score = grade_task1_best_move(
            best_move_uci=obs.get("best_move_uci", ""),
            engine_score_cp=obs.get("engine_score_cp", 0.001),
            explanation=obs.get("explanation", ""),
        )
    elif task == "sacrifice_detection":
        score = grade_task2_sacrifice(
            sacrifice_actually_exists=gt.get("sacrifice_exists", False),
            explanation=obs.get("explanation", ""),
        )
    else:
        score = grade_task3_game_review(
            explanation=obs.get("explanation", ""),
            game_moves=gt.get("game_moves", []),
        )

    score = round(min(0.999, max(0.001, float(score))), 4)
    return JSONResponse({"task": task, "score": score, "range": [0.001, 0.999]})


@app.get("/baseline")
async def run_baseline():
    """
    Trigger the baseline inference and return scores.
    Runs all 3 tasks with fixed test positions.
    """
    import asyncio, subprocess, sys
    # Run inference.py as subprocess and capture its output
    result = subprocess.run(
        [sys.executable, "inference.py"],
        capture_output=True, text=True, timeout=120
    )
    lines = result.stdout.strip().split("\n")
    end_line = next((l for l in lines if l.startswith("[END]")), None)
    return JSONResponse({
        "stdout": result.stdout,
        "end_line": end_line,
        "returncode": result.returncode,
    })


def main():
    import uvicorn
    uvicorn.run("server.app:app", host="0.0.0.0", port=7860)


if __name__ == "__main__":
    main()
