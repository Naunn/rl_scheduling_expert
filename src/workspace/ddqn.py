"""Double DQN only: train on a sampled schedule, then roll out the greedy policy in AirlineEnv.

python -m src.workspace.ddqn
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import REWARD_CONFIG
from src.data_prep import load_instance, sample
from src.rl.training_engine import train_double_dqn_on_schedule
from src.utils.eval import evaluate_double_dqn_with_env
from src.utils.prints import print_fleet_table, print_pretty_table, print_schedule_table
from src.utils.runtime import resolve_project_root

SCRIPT_DIR = str(Path.cwd())  # str(Path(__file__).resolve().parent)
if SCRIPT_DIR in sys.path:
    sys.path.remove(SCRIPT_DIR)


PROJECT_ROOT = resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ============================================================================
# SETTINGS
# ============================================================================
INSTANCE_NAME = "A01_6088570"  # any instance folder under data/
SEED = None  # None = new schedule every run
N = 150  # flights sampled from the instance
P_N = 10  # planes sampled
N_EPISODES = 500  # Double DQN training episodes
# ============================================================================


if __name__ == "__main__":
    flights, fleet, airports, dist_matrix = sample(load_instance(INSTANCE_NAME), N, P_N, SEED)

    print_schedule_table(flights, title="PRESCHEDULE")
    print_fleet_table(fleet)

    # --- training ---
    train_start = time.perf_counter()
    trained_agent, training_scores = train_double_dqn_on_schedule(
        flights,
        fleet,
        dist_matrix,
        penalty_per_min=REWARD_CONFIG["penalty_per_min"],
        use_clipping=REWARD_CONFIG["train_use_clipping"],
        model_name="DOUBLE_DQN",
        training_name="DDQN",
        n_episodes=N_EPISODES,
    )
    train_seconds = time.perf_counter() - train_start
    final_score = float(np.mean(training_scores[-10:])) if training_scores else 0.0
    print(f"\nDouble DQN training time: {train_seconds:.2f}s")
    print(f"Double DQN training score (mean of last 10 eps): {final_score:,.2f}")

    # --- greedy rollout (no exploration) ---
    inference_start = time.perf_counter()
    ddqn_reward, ddqn_breakdown = evaluate_double_dqn_with_env(
        trained_agent,
        flights,
        fleet,
        dist_matrix,
        penalty_per_min=REWARD_CONFIG["penalty_per_min"],
        use_clipping=REWARD_CONFIG["train_use_clipping"],
    )
    inference_seconds = time.perf_counter() - inference_start

    print_pretty_table(
        "DOUBLE DQN ASSIGNED SCHEDULE",
        ddqn_breakdown,
        columns=[
            "flight_id",
            "origin",
            "dest",
            "start",
            "passengers",
            "plane",
            "reward",
            "delay_minutes",
            "actual_start",
        ],
    )
    print(f"\nDouble DQN env total reward: {ddqn_reward:,.2f}")

    print_pretty_table(
        "TIME TAKEN (SECONDS)",
        pd.DataFrame(
            [
                {"step": "Double DQN training", "seconds": train_seconds},
                {"step": "Double DQN inference (one rollout)", "seconds": inference_seconds},
            ]
        ),
    )
