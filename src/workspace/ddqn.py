"""Double DQN only: train on a sampled schedule, then roll out the greedy policy in AirlineEnv.

python -m src.workspace.ddqn
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import REWARD_CONFIG
from src.data_prep import load_instance, random_sample
from src.rl.env import AirlineEnv, ClosestPlaneGreedySolver
from src.rl.training_engine import train_double_dqn_on_schedule
from src.utils.eval import evaluate_double_dqn_with_env
from src.utils.prints import print_fleet_table, print_pretty_table, print_schedule_table
from src.utils.runtime import resolve_project_root
from src.workspace.vns import VNS_TIME_LIMIT_S, plan_breakdown, policy_plan, vns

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
N = 50  # flights sampled from the instance
P_N = 5  # planes sampled
N_EPISODES = 1000  # Double DQN training episodes
# ============================================================================

# maybe using vns as a disruption solver, learning from it to solve distruption mutiple times, and then check whther RL hold this knowledge?
if __name__ == "__main__":
    instance = load_instance(INSTANCE_NAME)
    all_airports = instance[2]  # one fixed airport list, so the model's input size fits every sampled schedule

    split_n = 10
    step = len(instance[0]) // split_n
    instance_splits = [instance[0][i * step : (i + 1) * step] for i in range(split_n)]
    instance = (instance_splits[0], *instance[1:])

    flights, fleet, airports, dist_matrix = random_sample(instance, N, P_N, SEED)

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
        airports=all_airports,
    )
    train_seconds = time.perf_counter() - train_start
    final_score = float(np.mean(training_scores[-10:])) if training_scores else 0.0
    print(f"\nDouble DQN training time: {train_seconds:.2f}s")
    print(f"Double DQN training score (mean of last 10 eps): {final_score:,.2f}")

    # --- check trained policy on same schedule ---
    inference_start = time.perf_counter()
    ddqn_reward, ddqn_breakdown = evaluate_double_dqn_with_env(
        trained_agent,
        flights,
        fleet,
        dist_matrix,
        penalty_per_min=REWARD_CONFIG["penalty_per_min"],
        use_clipping=REWARD_CONFIG["train_use_clipping"],
        airports=all_airports,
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

    # --- check trained policy on NEW schedule ---
    # DDQN
    new_flights, new_fleet, new_airports, new_dist_matrix = random_sample(instance, N, P_N, SEED)

    # Expert as baseline (VNS)
    env = AirlineEnv(
        new_flights,
        new_fleet,
        new_dist_matrix,
        new_airports,
        penalty_per_min=REWARD_CONFIG["penalty_per_min"],
        use_clipping=REWARD_CONFIG["train_use_clipping"],
    )

    vns_start = time.perf_counter()
    greedy_plan = policy_plan(env, ClosestPlaneGreedySolver())  # VNS starting point only

    print(f"\nVNS ({VNS_TIME_LIMIT_S}s budget), improvements:")
    vns_plan, vns_reward, history = vns(env, greedy_plan, VNS_TIME_LIMIT_S, SEED)
    vns_seconds = time.perf_counter() - vns_start
    print(f"  VNS time taken (greedy start + search): {vns_seconds:.2f}s")
    results = {"VNS": (vns_reward, vns_seconds)}

    vns_breakdown = plan_breakdown(env, vns_plan)
    print_pretty_table("PER-FLIGHT VNS PLAN", vns_breakdown)
    print_pretty_table(
        "TOTAL ENV REWARD",
        pd.DataFrame(
            [{"method": name, "reward": float(r), "seconds": round(sec, 2)} for name, (r, sec) in results.items()]
        ),
    )

    new_ddqn_reward, new_ddqn_breakdown = evaluate_double_dqn_with_env(
        trained_agent,
        new_flights,
        new_fleet,
        new_dist_matrix,
        penalty_per_min=REWARD_CONFIG["penalty_per_min"],
        use_clipping=REWARD_CONFIG["train_use_clipping"],
        airports=all_airports,
    )
    print_pretty_table(
        "DOUBLE DQN ASSIGNED (NEW) SCHEDULE",
        new_ddqn_breakdown,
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
    print(f"\nDouble DQN env total reward: {new_ddqn_reward:,.2f}")
