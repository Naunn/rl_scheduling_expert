"""Per-flight comparison of the optimal Gurobi baseline (src/experts/gurobi.py) with a Double DQN
trained on the same schedule."""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import REWARD_CONFIG
from src.data_prep import load_instance, random_sample
from src.experts.gurobi import solve_assignment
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

    N = 60
    P_N = 10
    # True: Gurobi may only run as long as the Double DQN trained; False: default BASELINE_SOLVER_CONFIG limit
    LIMIT_GUROBI_TO_DQN_TIME = True

    flights, fleet, airports, dist_matrix = random_sample(load_instance(INSTANCE_NAME), N, P_N, SEED)

    print_schedule_table(flights, title="PRESCHEDULE")
    print_fleet_table(fleet)

    train_start = time.perf_counter()
    trained_agent, training_scores = train_double_dqn_on_schedule(
        flights,
        fleet,
        dist_matrix,
        penalty_per_min=REWARD_CONFIG["penalty_per_min"],
        use_clipping=REWARD_CONFIG["train_use_clipping"],
        n_episodes=500,
    )
    train_seconds = time.perf_counter() - train_start
    print(f"\nDouble DQN training time: {train_seconds:.2f}s")

    solve_start = time.perf_counter()
    plan = solve_assignment(
        flights,
        fleet,
        dist_matrix,
        penalty_per_min=REWARD_CONFIG["penalty_per_min"],
        use_clipping=REWARD_CONFIG["train_use_clipping"],
        require_optimal=False,
        time_limit_s=train_seconds if LIMIT_GUROBI_TO_DQN_TIME else None,
    )
    solve_seconds = time.perf_counter() - solve_start
    print(f"\nGurobi solve time: {solve_seconds:.2f}s")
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
        f"\nOptimal Gurobi objective (= -env reward): {objective_value:,.2f}  -> optimal env reward {-objective_value:,.2f}\n"
    )

    env_reward, _ = evaluate_schedule_with_env(
        assigned_records,
        fleet,
        dist_matrix,
        assigned_plane_by_flight_id,
        penalty_per_min=REWARD_CONFIG["penalty_per_min"],
        use_clipping=REWARD_CONFIG["train_use_clipping"],
    )
    print(f"\nEnvironment-style reward for the Gurobi schedule: {env_reward:,.2f}")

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

    gurobi_reward, gurobi_breakdown = evaluate_schedule_with_env(
        assigned_records,
        fleet,
        dist_matrix,
        assigned_plane_by_flight_id,
        penalty_per_min=REWARD_CONFIG["penalty_per_min"],
        use_clipping=REWARD_CONFIG["train_use_clipping"],
    )

    comparison_df = gurobi_breakdown["breakdown"][
        ["flight_id", "plane", "reward", "delay_minutes", "actual_start"]
    ].rename(
        columns={
            "plane": "gurobi_plane",
            "reward": "gurobi_reward",
            "delay_minutes": "gurobi_delay_minutes",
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
        suffixes=("_gurobi", "_ddqn"),
    )
    comparison_df["reward_delta"] = comparison_df["gurobi_reward"] - comparison_df["ddqn_reward"]

    print_pretty_table(
        "PER-FLIGHT GUROBI VS DOUBLE DQN COMPARISON",
        comparison_df,
        columns=[
            "flight_id",
            "gurobi_plane",
            "ddqn_plane",
            "gurobi_reward",
            "ddqn_reward",
            "reward_delta",
            "gurobi_delay_minutes",
            "ddqn_delay_minutes",
            "actual_start_gurobi",
            "actual_start_ddqn",
        ],
    )
    print(f"\nGurobi env-style total reward: {gurobi_reward:,.2f}")
    ddqn_vs_gurobi = (ddqn_reward - gurobi_reward) / abs(gurobi_reward) if gurobi_reward else 0.0
    print(f"Double DQN env-style total reward: {ddqn_reward:,.2f} ({ddqn_vs_gurobi:+.1%})")

    print_pretty_table(
        "TIME TAKEN (SECONDS)",
        pd.DataFrame(
            [
                {"step": "Gurobi solve", "seconds": solve_seconds},
                {"step": "Double DQN training", "seconds": train_seconds},
                {"step": "Double DQN inference (one rollout)", "seconds": inference_seconds},
            ]
        ),
    )

# one may argue that it is strongly biased toward speed of learning of given algorithms - yes but we need to answer in timely manner. We can compare on which time our soultion is strong enough even in simple form.
# we may formulate this as sending planes on purpose.
# first comparison is to learn non disrupted schedule
# then is to comapre with disrupted answer, and to compare with little trained disrupted to check again, as a faster reaction
