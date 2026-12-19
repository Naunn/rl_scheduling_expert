"""Disruption scenarios of a base schedule: generation, expert (VNS) solving, and evaluation of a DQN agent.

Every plan is scored with plan_reward on the same env, so stale / greedy / VNS / DDQN are directly comparable.
"""

import time

import pandas as pd

from src.config import DISRUPTION_ACTIONS_CONFIG, REWARD_CONFIG
from src.rl.env import AirlineEnv, ClosestPlaneGreedySolver, DQNSolver
from src.workspace.vns import plan_reward, policy_plan, vns


def disrupt(flights: list[dict], plan: list[int], rng, frac: float, lo: float, hi: float):
    """Delay a random `frac` of flights by U(lo, hi) minutes; re-sort by start, permuting the plan along."""
    flights = [dict(f) for f in flights]
    for i in rng.sample(range(len(flights)), max(1, int(len(flights) * frac))):
        flights[i]["start"] += rng.uniform(lo, hi)
    order = sorted(range(len(flights)), key=lambda i: flights[i]["start"])
    return [flights[i] for i in order], [plan[i] for i in order]


def solve(flights, fleet, dist, airports, vns_s: float, start_plan=None):
    """(env, greedy plan, VNS plan, VNS seconds). VNS starts from the better of greedy and start_plan.
    start_plan is also the env's incumbent: the agent sees which worker had each flight in it."""
    env = AirlineEnv(
        flights,
        fleet,
        dist,
        airports,
        penalty_per_min=REWARD_CONFIG["penalty_per_min"],
        use_clipping=REWARD_CONFIG["train_use_clipping"],
        incumbent_plan=start_plan,
    )
    t = time.perf_counter()
    greedy = policy_plan(env, ClosestPlaneGreedySolver())
    start = greedy
    if start_plan is not None and plan_reward(env, start_plan) > plan_reward(env, greedy):
        start = start_plan
    vns_plan, _, _ = vns(env, start, vns_s, None)
    return env, greedy, vns_plan, time.perf_counter() - t


def make_disruption(base_flights, base_plan, fleet, dist, airports, rng, vns_s: float):
    """Base schedule with some flights delayed (DISRUPTION_ACTIONS_CONFIG):
    (env, greedy, VNS, VNS seconds, stale plan). Stale = the base plan kept unchanged."""
    cfg = DISRUPTION_ACTIONS_CONFIG
    flights, stale = disrupt(
        base_flights, base_plan, rng, cfg["delay_count_fraction"], cfg["delay_min_minutes"], cfg["delay_max_minutes"]
    )
    return (*solve(flights, fleet, dist, airports, vns_s, start_plan=stale), stale)


def evaluate(agent, instances, split: str) -> pd.DataFrame:
    """One row per make_disruption instance: rewards of stale / greedy / VNS / DDQN (greedy policy) plans."""
    agent.policy_net.eval()
    rows = []
    for k, (env, _, vns_plan, vns_s, stale) in enumerate(instances):
        t = time.perf_counter()
        rl_plan = policy_plan(env, DQNSolver(agent))
        rl_s = time.perf_counter() - t
        st, g = plan_reward(env, stale), plan_reward(env, policy_plan(env, ClosestPlaneGreedySolver()))
        v, r = plan_reward(env, vns_plan), plan_reward(env, rl_plan)
        rows.append(
            {
                "split": split,
                "disruption": k,
                "stale": st,
                "greedy": g,
                "vns": v,
                "ddqn": r,
                "gap_closed": (r - st) / max(1e-6, v - st),  # 1.0 = as good as VNS, 0 = no better than the stale plan
                "vns_s": round(vns_s, 2),
                "ddqn_s": round(rl_s, 3),
                "cancelled": rl_plan.count(env.cancel_action),
            }
        )
    agent.policy_net.train()
    return pd.DataFrame(rows)


def plot_results(results: pd.DataFrame, path) -> None:
    """Per split: total reward of stale / VNS / DDQN for every disruption, disruptions sorted by the stale reward."""
    import matplotlib.pyplot as plt

    splits = sorted(results.split.unique())
    fig, axes = plt.subplots(1, len(splits), figsize=(6 * len(splits), 4), sharey=True, squeeze=False)
    for ax, split in zip(axes[0], splits):
        d = results[results.split == split].sort_values("stale").reset_index(drop=True)
        for col, color in (("stale", "#9c9c9c"), ("vns", "#257de0"), ("ddqn", "#f47230")):
            ax.plot(
                d.index,
                d[col],
                color=color,
                lw=2 if len(d) <= 50 else 1,
                marker="o" if len(d) <= 50 else None,
                ms=4,
                label=col,
            )
        ax.set(title=f"{split} ({len(d)} disruptions)", xlabel="disruption (sorted by stale reward)")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("total reward (higher = better)")
    axes[0][0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
