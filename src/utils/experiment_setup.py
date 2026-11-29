"""Shared orchestration helpers for the experiment scripts.

The experiments train and compare the same set of DQN / Double DQN ablation variants ("full"
model, attention-only / no expert bias, and the fully-vanilla "idle" baseline) using the same
train/evaluate/report logic; this module is the single place that builds those variants and runs
them, so each experiment script only differs in the loop it builds around them.
"""

import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from src.config import (
    AGENT_VARIANT_OVERRIDES,
    BASELINE_SOLVER_CONFIG,
    DISRUPTION_ACTIONS_CONFIG,
    MODEL_HYPERPARAMS,
    MODEL_TRAINING_PARAMS,
    REWARD_CONFIG,
)
from src.experts import BaselineSolverError
from src.rl.agent import DoubleDQNAgent, DQNAgent
from src.rl.env import (
    AirlineEnv,
    ClosestPlaneGreedySolver,
    DQNSolver,
    RandomSolver,
    run_unified_execution,
)
from src.rl.training_engine import (
    get_model_filename,
    initialize_agent,
    reset_agent_exploration,
    train_dqn_iteration,
)
from src.utils.logging import log_subsection, logger
from src.utils.optimal import OptimalBaselineSolver, plan_schedule, solver_display_name

AGENT_CLASSES: dict[str, type] = {"DQN": DQNAgent, "DOUBLE_DQN": DoubleDQNAgent}
ALGO_LABELS: dict[str, str] = {"DQN": "DQN", "DOUBLE_DQN": "Double DQN"}

AgentTable = dict[str, dict[str, Any]]  # agents[variant][algo] -> agent instance


def _variant_tag(variant: str) -> str:
    """Checkpoint/training-name suffix for a variant: "full" stays unsuffixed for backward-compat."""
    return "" if variant == "full" else f"_{variant}"


def variant_label(variant: str, algo: str) -> str:
    """Human-readable display name, e.g. 'Double DQN (idle)' / 'DQN (full)'."""
    return f"{ALGO_LABELS[algo]} ({variant})"


def variant_score_key(variant: str, algo: str) -> str:
    """Machine key used in returned score dicts, e.g. 'double_dqn_idle' / 'dqn_full'."""
    return f"{algo.lower()}_{variant}"


def build_disruption_actions(n_flights: int) -> list[dict[str, Any]]:
    """Builds the disruption-action list (delay a fraction of flights + reroute one origin)."""
    cfg = DISRUPTION_ACTIONS_CONFIG
    return [
        {
            "action": "add_delay",
            "target": "random",
            "count": max(1, int(n_flights * cfg["delay_count_fraction"])),
            "min_delay": cfg["delay_min_minutes"],
            "max_delay": cfg["delay_max_minutes"],
        },
        {
            "action": "replace_airport",
            "target": "random",
            "field": cfg["replace_airport_field"],
            "method": cfg["replace_airport_method"],
        },
    ]


def build_variant_agents(
    dummy_env: AirlineEnv,
    algos: list[str],
    variants: list[str] | None = None,
) -> AgentTable:
    """Instantiates one agent per (variant, algo) pair declared in AGENT_VARIANT_OVERRIDES.

    Returns agents[variant][algo] -> agent, e.g. agents["full"]["DOUBLE_DQN"].
    """
    variants = variants if variants is not None else list(AGENT_VARIANT_OVERRIDES.keys())
    agents: AgentTable = {}
    for variant in variants:
        agents[variant] = {}
        for algo in algos:
            hyperparams = copy.deepcopy(MODEL_HYPERPARAMS[algo])
            hyperparams.update(AGENT_VARIANT_OVERRIDES[variant])
            agents[variant][algo] = initialize_agent(dummy_env, AGENT_CLASSES[algo], hyperparams)
    return agents


def evaluate_agent_performance(env: AirlineEnv, solver: Any, name: str, verbose: bool = False) -> tuple[float, float]:
    """Runs one evaluation pass of a solver; verbose=True also logs the per-flight schedule."""
    if hasattr(solver, "agent") and hasattr(solver.agent, "policy_net"):
        solver.agent.policy_net.eval()

    return run_unified_execution(
        env=copy.deepcopy(env),
        solver=solver,
        flights=env.flights,
        solver_name=name,
        verbose=verbose,
    )


def print_results_table(results: dict[str, tuple[float, float]], name: str) -> None:
    """Logs an aligned profit/delay table per strategy under an "Evaluation: <name>" header."""
    log_subsection(f"Evaluation: {name}")
    rows = [f"  {'Strategy':<22} {'Profit':>14} {'Delay':>12}"]
    rows += [
        f"  {strategy:<22} {f'${profit:,.0f}':>14} {f'{delay:,.0f} min':>12}"
        for strategy, (profit, delay) in results.items()
    ]
    logger.info("\n".join(rows))


def optimal_baseline_label() -> str:
    """e.g. "Gurobi (optimal)"; "(best found)" when BASELINE_SOLVER_CONFIG["require_optimal"] is False."""
    proof = "optimal" if BASELINE_SOLVER_CONFIG["require_optimal"] else "best found"
    return f"{solver_display_name()} ({proof})"


def baseline_solvers(include_optimal: bool = False) -> dict[str, Any]:
    """Random and Greedy baselines, plus the optimal baseline (BASELINE_SOLVER_CONFIG) if include_optimal."""
    solvers: dict[str, Any] = {
        "Random Baseline": RandomSolver(),
        "Greedy Baseline": ClosestPlaneGreedySolver(),
    }
    if include_optimal:
        solvers[optimal_baseline_label()] = OptimalBaselineSolver()
    return solvers


def build_solvers(agents: AgentTable, include_optimal: bool = False) -> dict[str, Any]:
    """Baselines plus one DQNSolver per (variant, algo) agent currently built."""
    solvers = baseline_solvers(include_optimal)
    for variant, by_algo in agents.items():
        for algo, agent in by_algo.items():
            solvers[variant_label(variant, algo)] = DQNSolver(agent)
    return solvers


def make_eval_env(
    flights: list[dict[str, Any]],
    planes: dict[str, Any],
    dist_dict: dict[Any, float],
    airports: list[str],
    penalty_per_min: int,
) -> AirlineEnv:
    """The environment every method is evaluated (and the optimal baseline solved) in."""
    return AirlineEnv(
        flights, planes, dist_dict, airports, penalty_per_min, use_clipping=REWARD_CONFIG["final_eval_use_clipping"]
    )


Schedule = tuple[list[dict[str, Any]], dict[str, Any], list[str], dict[Any, float]]  # flights, planes, airports, dist

MAX_SCHEDULE_ATTEMPTS = 10
# Seed offset between retry attempts, so a retried schedule never repeats another iteration's seed.
RETRY_SEED_STRIDE = 1_000_003


def build_schedule_with_retries(
    build: Callable[[int], Schedule],
    penalty_per_min: int,
    include_optimal: bool,
    label: str,
    max_attempts: int = MAX_SCHEDULE_ATTEMPTS,
) -> Schedule:
    """Builds a schedule with build(attempt) and, if include_optimal, solves the optimal baseline on
    it right away (the plan is cached for the later evaluation). If the solver fails on that
    schedule, `build` is called again with the next attempt number for a fresh schedule, so the
    experiment's current iteration is retried rather than lost -- and before any training time is
    spent on it. Non-retryable failures (e.g. a license size limit) are raised immediately.
    """
    solver_name = solver_display_name()
    last_error: BaselineSolverError | None = None
    for attempt in range(max_attempts):
        schedule = build(attempt)
        if not include_optimal:
            return schedule
        flights, planes, airports, dist_dict = schedule
        try:
            plan = plan_schedule(make_eval_env(flights, planes, dist_dict, airports, penalty_per_min))
        except BaselineSolverError as e:
            if not e.retryable:
                raise
            last_error = e
            logger.warning(
                f"{label}: {solver_name} baseline failed on schedule attempt {attempt + 1}/{max_attempts} ({e}); "
                "drawing a new schedule for the same iteration"
            )
            continue
        outcome = "proven optimal" if plan.proven_optimal else f"best found, not proven (gap {plan.gap:.0%})"
        logger.info(
            f"{solver_name} baseline: {outcome} in {plan.solve_seconds:.1f}s, reward {plan.predicted_reward:,.0f}"
        )
        return schedule
    raise BaselineSolverError(
        f"{label}: {solver_name} baseline failed on {max_attempts} schedules in a row (last: {last_error}). If it "
        "keeps missing its time limit, the schedules are too large to prove optimal: reduce MAX_FLIGHTS / MAX_PLANES, "
        'raise BASELINE_SOLVER_CONFIG["time_limit_s"], or set BASELINE_SOLVER_CONFIG["require_optimal"] = False '
        "to accept its best plan.",
        retryable=False,
    ) from last_error


def evaluate_models_on_schedule(
    agents: AgentTable,
    schedule_flights: list[dict[str, Any]],
    planes: dict[str, Any],
    dist_dict: dict[Any, float],
    airports: list[str],
    penalty_per_min: int,
    eval_label: str,
    show_schedule: bool = False,
    include_optimal: bool = False,
) -> dict[str, tuple[float, float]]:
    """Evaluates every current solver (baselines + all built agent variants) on one schedule."""
    eval_env = make_eval_env(schedule_flights, planes, dist_dict, airports, penalty_per_min)
    results = {
        name: evaluate_agent_performance(eval_env, solver, name, show_schedule)
        for name, solver in build_solvers(agents, include_optimal).items()
    }
    print_results_table(results, eval_label)
    return results


def train_agents_on_schedule(
    agents: AgentTable,
    schedule_flights: list[dict[str, Any]],
    planes: dict[str, Any],
    dist_dict: dict[Any, float],
    airports: list[str],
    penalty_per_min: int,
    meta_dims: tuple[int, int, int],
    checkpoint_dir: Path,
    n_iterations: int,
    phase_name: str,
    verbose: bool = True,
    n_episodes: int | None = None,
) -> dict[str, list[float]]:
    """Trains every (variant, algo) agent for n_iterations training-iteration passes on a schedule,
    saving each agent's weights to checkpoint_dir after every iteration. n_episodes overrides the
    per-algo MODEL_TRAINING_PARAMS episode count.

    Matches the historical behavior of this loop: the returned score list per (variant, algo) is
    whichever training iteration ran *last* (each iteration reassigns, not accumulates).
    """
    scores: dict[str, list[float]] = {
        variant_score_key(variant, algo): [] for variant, by_algo in agents.items() for algo in by_algo
    }

    for iteration in range(1, n_iterations + 1):
        rounds = f", round {iteration}/{n_iterations}" if n_iterations > 1 else ""
        log_subsection(f"Training: {phase_name}{rounds}")

        for variant, by_algo in agents.items():
            for algo, agent in by_algo.items():
                episodes = n_episodes if n_episodes is not None else MODEL_TRAINING_PARAMS[algo]["n_episodes"]
                hyperparams = copy.deepcopy(MODEL_HYPERPARAMS[algo])
                hyperparams.update(AGENT_VARIANT_OVERRIDES[variant])
                reset_agent_exploration(agent, episodes, hyperparams)

                env = AirlineEnv(
                    schedule_flights,
                    planes,
                    dist_dict,
                    airports,
                    penalty_per_min,
                    use_clipping=REWARD_CONFIG["train_use_clipping"],
                )
                scores[variant_score_key(variant, algo)] = train_dqn_iteration(
                    agent,
                    env,
                    episodes,
                    iteration,
                    model_name=algo,
                    training_name=variant_label(variant, algo),
                    verbose=verbose,
                )

                model_tag = f"{algo}_{phase_name}{_variant_tag(variant)}"
                checkpoint_path = get_model_filename(checkpoint_dir, iteration, *meta_dims, episodes, model_tag)
                torch.save(agent.policy_net.state_dict(), checkpoint_path)

    return scores


def replay_schedule_with_policy(
    schedule: list[dict],
    fleet: dict,
    dist_dict: dict,
    action_selector,
    penalty_per_min: float,
    use_clipping: bool,
    airports: list[str] | None = None,
):
    airports = airports or sorted(
        {f["origin"] for f in schedule} | {f["dest"] for f in schedule} | {p["initial_airport"] for p in fleet.values()}
    )
    env = AirlineEnv(
        flights=schedule,
        plane_configs=fleet,
        dist_dict=dist_dict,
        cities=airports,
        penalty_per_min=penalty_per_min,  # type: ignore
        use_clipping=use_clipping,
    )

    total_reward = 0.0
    rows = []
    env.reset()

    for flight in schedule:
        action_idx = action_selector(env, flight)
        plane_name = env.action_name(action_idx)
        _, reward, done, info = env.step(action_idx)
        total_reward += reward

        rows.append(
            {
                "flight_id": flight["id"],
                "origin": flight["origin"],
                "dest": flight["dest"],
                "start": flight["start"],
                "passengers": flight["pass"],
                "plane": plane_name,
                "reward": float(reward),
                "cumulative_reward": float(total_reward),
                "delay_minutes": float(info["delay_minutes"]),
                "actual_start": float(info["actual_start"]),
                "arrival_at_dest": float(info["arrival_at_dest"]),
                "assignment_cost": float(info["assignment_cost"]),
                "revenue": float(info["revenue"]),
                "relocation_penalty": float(info["relocation_penalty"]),
                "delay_penalty": float(info["delay_penalty"]),
                "capacity_slack_penalty": float(info["capacity_slack_penalty"]),
            }
        )

        if done:
            break

    return float(total_reward), pd.DataFrame(rows)
