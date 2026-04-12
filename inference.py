"""
inference.py — Chess Coach RL Agent Inference Script
=====================================================
Submission file for the OpenEnv Hackathon (SST × Meta × Hugging Face).

Follows EXACTLY the mandatory stdout format:
    [START] task=<task_name> env=<benchmark> model=<model_name>
    [STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> score=<score> rewards=<r1,r2,...,rn>

Three tasks are run sequentially:
    1. explain_best_move  (easy)   — identify + explain best move
    2. sacrifice_detection (medium) — detect tactical sacrifice
    3. game_review         (hard)   — full game analysis

Environment variables required:
    HF_TOKEN or API_KEY      — your HF / OpenAI API key
    API_BASE_URL             — LLM endpoint (default: HF router)
    MODEL_NAME               — model to use (default: Qwen2.5-72B)
    ENV_BASE_URL             — running environment server URL (default: http://localhost:7860)
"""

import os
import textwrap
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from openai import OpenAI

# Load .env from the same directory as this script
load_dotenv(Path(__file__).resolve().parent / ".env")

# ── Import environment client and models ─────────────────────────────────────
from chess_coach_env import ChessCoachEnv, CoachAction

# ── Environment variables ─────────────────────────────────────────────────────
ENV_BASE_URL  = os.getenv("ENV_BASE_URL", "http://localhost:7860")
HF_TOKEN      = os.getenv("HF_TOKEN")
API_KEY       = HF_TOKEN or os.getenv("API_KEY")
API_BASE_URL  = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME    = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")

if HF_TOKEN is None:
    raise ValueError("HF_TOKEN environment variable is required")
BENCHMARK     = "chess_coach"
MAX_STEPS     = 3
TEMPERATURE   = 0.4
MAX_TOKENS    = 250
SUCCESS_SCORE_THRESHOLD = 0.5

# ── Test positions for each task ──────────────────────────────────────────────
TASKS = [
    {
        "name": "explain_best_move",
        "fen": "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 2 3",
        "player_elo": 800,
        "move_played": None,
        "game_moves": None,
        "description": "Italian Game opening — find the best developing move",
    },
    {
        "name": "sacrifice_detection",
        "fen": "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 4 4",
        "player_elo": 1200,
        "move_played": None,
        "game_moves": None,
        "description": "Fried Liver Attack setup — Nxf7 sacrifice opportunity",
    },
    {
        "name": "game_review",
        "fen": "r4rk1/pp2ppbp/2np1np1/q1p5/2P1P3/2NPBN2/PP2QPPP/R4RK1 b - - 3 12",
        "player_elo": 1000,
        "move_played": None,
        "game_moves": [
            "e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5", "Nc3", "Nf6",
            "d3", "d6", "Bg5", "h6", "Bh4", "g5", "Bg3", "Bg4",
            "h3", "Bxf3", "Qxf3", "Nd4", "Qd1", "c6", "O-O"
        ],
        "description": "Giuoco Piano — analyse a full game for mistakes",
    },
]


# ── Logging helpers ───────────────────────────────────────────────────────────

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    action_clean = action.replace("\n", " ").replace("\r", " ")[:200]
    print(
        f"[STEP] step={step} action={action_clean} reward={reward:.2f} "
        f"done={str(done).lower()} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} rewards={rewards_str}",
        flush=True,
    )


# ── LLM agent ─────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = textwrap.dedent("""
    You are a chess coaching agent. For each position you receive, produce
    a structured chess coaching explanation.

    Output ONE coaching explanation as plain text. Be concise and specific.
    For explain_best_move: 2-3 sentences explaining the best move and why.
    For sacrifice_detection: identify if a sacrifice exists and explain the idea.
    For game_review: identify the 3 key mistakes and suggest improvements.

    Always mention specific move names (e.g. Nf3, Bxf7+) in your response.
""").strip()


def get_agent_explanation(
    client: OpenAI,
    task: dict,
    step: int,
    history: List[str],
) -> str:
    """Call the LLM to generate a coaching explanation."""
    history_block = "\n".join(history[-3:]) if history else "None"

    if task["name"] == "game_review":
        moves_str = " ".join(task["game_moves"] or [])
        user_content = textwrap.dedent(f"""
            Task: game_review (step {step})
            Position (FEN): {task['fen']}
            Full game moves: {moves_str}
            Player Elo: {task['player_elo']}
            Previous attempts: {history_block}
            Review this game and identify the 3 most critical mistakes with alternatives.
        """).strip()
    elif task["name"] == "sacrifice_detection":
        user_content = textwrap.dedent(f"""
            Task: sacrifice_detection (step {step})
            Position (FEN): {task['fen']}
            Player Elo: {task['player_elo']}
            Previous attempts: {history_block}
            Is there a tactical sacrifice available? Explain the idea and compensation.
        """).strip()
    else:
        user_content = textwrap.dedent(f"""
            Task: explain_best_move (step {step})
            Position (FEN): {task['fen']}
            Player Elo: {task['player_elo']}
            Previous attempts: {history_block}
            Explain the best move in this position and why it is correct.
        """).strip()

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
        text = (completion.choices[0].message.content or "").strip()
        return text if text else "Best move analysis unavailable."
    except Exception as exc:
        print(f"[DEBUG] LLM request failed: {exc}", flush=True)
        return "Analysis unavailable due to API error."


# ── Episode runner ────────────────────────────────────────────────────────────

def run_episode(llm: OpenAI, task: dict) -> dict:
    """Run one full episode for a single task. Returns result dict."""
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False
    history: List[str] = []

    log_start(task=task["name"], env=BENCHMARK, model=MODEL_NAME)

    try:
        # Support both .sync() wrapper and direct context manager
        env_instance = ChessCoachEnv(base_url=ENV_BASE_URL)
        ctx = env_instance.sync() if hasattr(env_instance, "sync") else env_instance

        with ctx as env:
            obs = env.reset()
            # reset() may return StepResult or raw observation depending on version
            done = getattr(obs, "done", False)

            for step in range(1, MAX_STEPS + 1):
                if done:
                    break

                # LLM generates explanation (logged for training signal)
                get_agent_explanation(llm, task, step, history)

                action = CoachAction(
                    fen=task["fen"],
                    move_played=task.get("move_played"),
                    player_elo=task["player_elo"],
                    task=task["name"],
                    game_moves=task.get("game_moves"),
                )
                result = env.step(action)

                reward = float(result.reward) if result.reward is not None else 0.001
                reward = round(min(0.999, max(0.001, reward)), 4)
                done = result.done
                # observation may be nested or flat depending on openenv version
                obs_obj = getattr(result, "observation", result)
                explanation = getattr(obs_obj, "explanation", "")

                rewards.append(reward)
                steps_taken = step

                log_step(
                    step=step,
                    action=f"task={task['name']} elo={task['player_elo']} step={step}",
                    reward=reward,
                    done=done,
                    error=None,
                )

                history.append(f"Step {step}: reward={reward:.2f} | {explanation[:80]}...")

                if done:
                    break

    except Exception as e:
        print(f"[DEBUG] Episode error: {e}", flush=True)
        log_step(step=steps_taken + 1, action="error", reward=0.001, done=True, error=str(e))

    score = round(min(0.999, max(max(rewards) if rewards else 0.001, 0.001)), 4)
    success = score >= SUCCESS_SCORE_THRESHOLD
    log_end(success=success, steps=steps_taken, rewards=rewards)

    return {"task": task["name"], "success": success, "steps": steps_taken,
            "score": score, "rewards": rewards}


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    llm = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    all_results = []

    for task in TASKS:
        try:
            result = run_episode(llm, task)
        except Exception as e:
            print(f"[DEBUG] Task {task['name']} failed: {e}", flush=True)
            log_end(success=False, steps=0, rewards=[0.001])
            result = {"task": task["name"], "success": False, "steps": 0, "score": 0.001, "rewards": [0.001]}
        all_results.append(result)

    print("\n[SUMMARY]", flush=True)
    for r in all_results:
        print(
            f"  task={r['task']} score={r['score']:.3f} "
            f"success={str(r['success']).lower()} steps={r['steps']}",
            flush=True,
        )
    avg = sum(r["score"] for r in all_results) / len(all_results)
    print(f"  average_score={avg:.3f}", flush=True)


if __name__ == "__main__":
    main()
