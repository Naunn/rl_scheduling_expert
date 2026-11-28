"""Per-flight comparison of the optimal CPLEX baseline (src/experts/cplex.py) with a Double DQN
trained on the same schedule."""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import REWARD_CONFIG
from src.data_prep import load_instance, random_sample
from src.experts.cplex import solve_assignment
from src.rl.training_engine import train_double_dqn_on_schedule
from src.utils.eval import evaluate_double_dqn_with_env, evaluate_schedule_with_env
from src.utils.prints import print_fleet_table, print_pretty_table, print_schedule_table
from src.utils.runtime import resolve_project_root

SCRIPT_DIR = str(Path.cwd())  # str(Path(__file__).resolve().parent)
if SCRIPT_DIR in sys.path:
    sys.path.remove(SCRIPT_DIR)


PROJECT_ROOT = resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


if __name__ == "__main__":
    INSTANCE_NAME = "A01_6088570"  # any instance folder under data/
    SEED = None  # None = new schedule every run

    N = 15
    P_N = 4

    flights, fleet, airports, dist_matrix = random_sample(load_instance(INSTANCE_NAME), N, P_N, SEED)

    print_schedule_table(flights, title="PRESCHEDULE")
    print_fleet_table(fleet)

    solve_start = time.perf_counter()
    plan = solve_assignment(
        flights,
        fleet,
        dist_matrix,
        penalty_per_min=REWARD_CONFIG["penalty_per_min"],
        use_clipping=REWARD_CONFIG["train_use_clipping"],
    )
    solve_seconds = time.perf_counter() - solve_start
    print(f"\nCPLEX solve time: {solve_seconds:.2f}s")
    objective_value = plan.objective
    assigned_plane_by_flight_id = {f["id"]: plane for f, plane in zip(flights, plan.planes)}
    assigned_records = [
        {**f, "assigned_plane": plane, "is_initial_hub_start": from_home}
        for f, plane, from_home in zip(flights, plan.planes, plan.starts_from_home)
    ]

    schedule_df = pd.DataFrame(assigned_records)
    print_pretty_table(
        "FINAL ASSIGNED SCHEDULE",
        schedule_df,
        columns=[
            "id",
            "origin",
            "dest",
            "start",
            "pass",
            "assigned_plane",
            "is_initial_hub_start",
        ],
    )
    print(
        f"\nOptimal CPLEX objective (= -env reward): {objective_value:,.2f}  -> optimal env reward {-objective_value:,.2f}\n"
    )

    env_reward, _ = evaluate_schedule_with_env(
        assigned_records,
        fleet,
        dist_matrix,
        assigned_plane_by_flight_id,
        penalty_per_min=REWARD_CONFIG["penalty_per_min"],
        use_clipping=REWARD_CONFIG["train_use_clipping"],
    )
    print(f"\nEnvironment-style reward for the CPLEX schedule: {env_reward:,.2f}")

    train_start = time.perf_counter()
    trained_agent, training_scores = train_double_dqn_on_schedule(
        assigned_records,
        fleet,
        dist_matrix,
        penalty_per_min=REWARD_CONFIG["penalty_per_min"],
        use_clipping=REWARD_CONFIG["train_use_clipping"],
        n_episodes=500,
    )
    train_seconds = time.perf_counter() - train_start
    print(f"\nDouble DQN training time: {train_seconds:.2f}s")
    final_score = float(np.mean(training_scores[-10:])) if training_scores else 0.0
    print(f"Double DQN training score (mean of last 10 eps): {final_score:,.2f}")
    inference_start = time.perf_counter()
    ddqn_reward, ddqn_breakdown = evaluate_double_dqn_with_env(
        trained_agent,
        assigned_records,
        fleet,
        dist_matrix,
        penalty_per_min=REWARD_CONFIG["penalty_per_min"],
        use_clipping=REWARD_CONFIG["train_use_clipping"],
    )
    inference_seconds = time.perf_counter() - inference_start

    cplex_reward, cplex_breakdown = evaluate_schedule_with_env(
        assigned_records,
        fleet,
        dist_matrix,
        assigned_plane_by_flight_id,
        penalty_per_min=REWARD_CONFIG["penalty_per_min"],
        use_clipping=REWARD_CONFIG["train_use_clipping"],
    )

    comparison_df = cplex_breakdown["breakdown"][
        ["flight_id", "plane", "reward", "delay_minutes", "actual_start"]
    ].rename(
        columns={
            "plane": "cplex_plane",
            "reward": "cplex_reward",
            "delay_minutes": "cplex_delay_minutes",
        }
    )
    comparison_df = comparison_df.merge(
        ddqn_breakdown[["flight_id", "plane", "reward", "delay_minutes", "actual_start"]].rename(
            columns={
                "plane": "ddqn_plane",
                "reward": "ddqn_reward",
                "delay_minutes": "ddqn_delay_minutes",
            }
        ),
        on="flight_id",
        how="left",
        suffixes=("_cplex", "_ddqn"),
    )
    comparison_df["reward_delta"] = comparison_df["cplex_reward"] - comparison_df["ddqn_reward"]

    print_pretty_table(
        "PER-FLIGHT CPLEX VS DOUBLE DQN COMPARISON",
        comparison_df,
        columns=[
            "flight_id",
            "cplex_plane",
            "ddqn_plane",
            "cplex_reward",
            "ddqn_reward",
            "reward_delta",
            "cplex_delay_minutes",
            "ddqn_delay_minutes",
            "actual_start_cplex",
            "actual_start_ddqn",
        ],
    )
    print(f"\nCPLEX env-style total reward: {cplex_reward:,.2f}")
    print(f"Double DQN env-style total reward: {ddqn_reward:,.2f}")

    print_pretty_table(
        "TIME TAKEN (SECONDS)",
        pd.DataFrame(
            [
                {"step": "CPLEX solve", "seconds": solve_seconds},
                {"step": "Double DQN training", "seconds": train_seconds},
                {"step": "Double DQN inference (one rollout)", "seconds": inference_seconds},
            ]
        ),
    )
