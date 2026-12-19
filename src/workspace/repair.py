"""Disruption repair: plan a day with VNS, generate many disruptions of it, train one Double DQN to repair
them (VNS repairs as expert), then test it on disruptions it has never seen.

python -m src.workspace.repair
"""

import random
import time

import pandas as pd

from src.config import DISRUPTION_ACTIONS_CONFIG, MODEL_HYPERPARAMS, REWARD_CONFIG
from src.data_prep import load_instance, random_sample
from src.rl.agent import DoubleDQNAgent
from src.rl.disruption import disrupt
from src.rl.env import AirlineEnv, ClosestPlaneGreedySolver
from src.rl.repair_env import RepairEnv
from src.rl.training_engine import initialize_agent, train_on_instances
from src.utils.prints import print_pretty_table
from src.workspace.vns import VNS_TIME_LIMIT_S, plan_reward, policy_plan, vns

INSTANCE_NAME = "A01_6088570"
SEED = None
N, P_N = 100, 10
N_TRAIN_SCENARIOS = 20  # disruptions the agent trains on (each solved once by VNS -> labels)
N_TEST_SCENARIOS = 5  # unseen disruptions for the generalisation test
EXPERT_VNS_S = VNS_TIME_LIMIT_S  # VNS budget per scenario (labels and test baseline)
N_EPISODES = 1000
EXPERT_BIAS_WEIGHT = 1.0  # imitation loss weight (global default 0.05 is too weak here)
EXPERT_DEMO_EVERY = 2  # every 2nd episode replays a scenario's VNS repair (global default 5)
LOG_EVERY = 50


def make_env(flights, fleet, dist, airports):
    return AirlineEnv(
        flights,
        fleet,
        dist,
        airports,
        penalty_per_min=REWARD_CONFIG["penalty_per_min"],
        use_clipping=REWARD_CONFIG["train_use_clipping"],
    )


def make_scenario(flights, plan, fleet, dist, airports, rng):
    """One disruption of the planned day: (disrupted env, stale plan, VNS repair, VNS reward, VNS seconds)."""
    cfg = DISRUPTION_ACTIONS_CONFIG
    d_flights, stale = disrupt(
        flights, plan, rng, cfg["delay_count_fraction"], cfg["delay_min_minutes"], cfg["delay_max_minutes"]
    )
    d_env = make_env(d_flights, fleet, dist, airports)
    t = time.perf_counter()
    vns_plan, vns_reward, _ = vns(d_env, stale, EXPERT_VNS_S, None)
    return d_env, stale, vns_plan, vns_reward, time.perf_counter() - t


def greedy_repair(env: RepairEnv, agent) -> list[int]:
    raw, done = env.reset(), False
    while not done:
        action = agent.choose_action(env.get_vector_state(raw), use_epsilon=False)
        raw, _, done, _ = env.step(action)
    return list(env.plan)


def evaluate(env: RepairEnv, agent, scenarios, split: str) -> pd.DataFrame:
    agent.policy_net.eval()
    rows = []
    for k, (d_env, stale, vns_plan, vns_reward, vns_s) in enumerate(scenarios):
        env.load(d_env, stale)
        t = time.perf_counter()
        rl_plan = greedy_repair(env, agent)
        rl_s = time.perf_counter() - t
        stale_r, rl_r = plan_reward(d_env, stale), plan_reward(d_env, rl_plan)
        rows.append(
            {
                "split": split,
                "scenario": k,
                "stale": stale_r,
                "vns": vns_reward,
                "ddqn": rl_r,
                # share of VNS's improvement over the stale plan that DDQN recovers (1.0 = as good as VNS)
                "gap_closed": (rl_r - stale_r) / max(1e-6, vns_reward - stale_r),
                "vns_s": round(vns_s, 2),
                "ddqn_s": round(rl_s, 3),
                "cancelled": rl_plan.count(d_env.cancel_action),
            }
        )
    agent.policy_net.train()
    return pd.DataFrame(rows)


if __name__ == "__main__":
    rng = random.Random(SEED)
    instance = load_instance(INSTANCE_NAME)
    airports = instance[2]  # full airport list: every scenario's state has the same size
    flights, fleet, _, dist = random_sample(instance, N, P_N, SEED)

    # 1. plan the undisrupted day
    env = make_env(flights, fleet, dist, airports)
    plan, _, _ = vns(env, policy_plan(env, ClosestPlaneGreedySolver()), VNS_TIME_LIMIT_S, SEED)

    # 2. disruptions of that day, each repaired once by VNS (expert labels / test baseline)
    print(f"\nSolving {N_TRAIN_SCENARIOS} + {N_TEST_SCENARIOS} disruption scenarios with VNS ({EXPERT_VNS_S}s each)")
    train = [make_scenario(flights, plan, fleet, dist, airports, rng) for _ in range(N_TRAIN_SCENARIOS)]
    test = [make_scenario(flights, plan, fleet, dist, airports, rng) for _ in range(N_TEST_SCENARIOS)]

    # 3. one agent, a random training scenario per episode
    repair_env = RepairEnv(train[0][0], train[0][1])
    hp = {**MODEL_HYPERPARAMS["DOUBLE_DQN"], "expert_bias_weight": EXPERT_BIAS_WEIGHT}
    agent = initialize_agent(repair_env, DoubleDQNAgent, hp)
    instances = [(RepairEnv(d_env, stale), vns_plan) for d_env, stale, vns_plan, _, _ in train]
    train_on_instances(agent, instances, N_EPISODES, EXPERT_DEMO_EVERY, rng, LOG_EVERY)

    # 4. seen vs unseen disruptions
    results = pd.concat([evaluate(repair_env, agent, train, "train"), evaluate(repair_env, agent, test, "test")])
    print_pretty_table("REPAIR RESULTS (gap_closed: 1.0 = as good as VNS, 0 = no better than stale)", results)
    print(results.groupby("split")[["gap_closed", "vns_s", "ddqn_s", "cancelled"]].mean())
