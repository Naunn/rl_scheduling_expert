"""Double DQN on one base schedule and its disruptions (VNS plans as expert demos).

Phase 1: learn the undisrupted base schedule. Phase 2: keep training on N disrupted versions of it (a random one
per episode). Test: disruptions never seen in training, vs greedy, VNS and the stale (unchanged) base plan.

python -m src.workspace.ddqn
"""

import logging
import pickle
import random
import sys
import time
from pathlib import Path

import pandas as pd
import torch

from src.config import MODEL_HYPERPARAMS
from src.data_prep import load_instance, random_sample
from src.rl.agent import DoubleDQNAgent
from src.rl.disruption import evaluate, make_disruption, plot_results, solve
from src.rl.training_engine import initialize_agent, train_on_instances
from src.utils.logging import FILE_FORMATTER, logger
from src.utils.runtime import resolve_project_root

SCRIPT_DIR = str(Path.cwd())  # str(Path(__file__).resolve().parent)
if SCRIPT_DIR in sys.path:
    sys.path.remove(SCRIPT_DIR)


PROJECT_ROOT = resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

pd.set_option("display.float_format", lambda x: "%.3f" % x)

# ============================================================================
# SETTINGS
# ============================================================================
INSTANCE_NAME = "A01_6088570"  # any instance folder under data/
SEED = 0  # None = new base schedule and disruptions every run
N = 50  # flights in the base schedule (generalisation got worse at 100: move up only once 50 works)
P_N = 5  # planes in the base schedule
# Scaling diagnostic (same base + test set): 20 -> 100 -> 300 train disruptions gave test gap vs stale
# -0.22 -> 0.19 -> 0.32 and train-test gap 1.21 -> 0.50 -> 0.20. Diversity is what makes it generalise.
N_TRAIN_DISRUPTIONS = 500  # disrupted versions of the base schedule, each solved once by VNS -> expert demos
N_TEST_DISRUPTIONS = 20  # unseen disruptions; with 5, one bad case moves the mean by ~0.3
EXPERT_VNS_S = 2  # VNS budget per schedule (expert labels and test baseline); 320 solves ~ 11 min
N_BASE_EPISODES = 300  # phase 1: the undisrupted day; short, it is 1 schedule and would be memorised
# phase 2: at 1000 episodes / 300 disruptions train fit dropped to 0.52 (underfit, ~3 visits each);
# 3000 gives ~10 visits per disruption (5 demo + 5 own)
N_EPISODES = 3000
# 1.0 = DDQN maximises the undiscounted episode return = plan_reward, the objective VNS, greedy and the table use.
# (global default 0.99 weighs flight 50 at ~0.61, i.e. a different objective)
GAMMA = 1.0
EXPERT_BIAS_WEIGHT = 1.0  # imitation loss weight (global default 0.05 is too weak: agent barely beat its baseline)
EXPERT_DEMO_EVERY = 2  # every 2nd episode replays the schedule's VNS plan
# "bc": the agent's own episodes are unlabelled (imitates expert demos only).
# "dagger": its own episodes in phase 2 are labelled by VNS re-planning from wherever the agent went.
METHOD = "dagger"
# Solved base day + disruptions are saved here and reused, so every METHOD runs on identical problems
# (VNS is time-limited, so re-solving gives a slightly different base plan each run). Delete to regenerate.
CACHE = (
    PROJECT_ROOT
    / "data"
    / "cache"
    / f"ddqn_{INSTANCE_NAME}_N{N}_P{P_N}_seed{SEED}_{N_TRAIN_DISRUPTIONS}+{N_TEST_DISRUPTIONS}_vns{EXPERT_VNS_S}.pkl"
)
# VNS budget per re-plan, re-plans per episode, early stop. Re-plans get the same budget as the demos (EXPERT_VNS_S),
# so the agent never sees two experts of different strength disagreeing. patience: stop a re-plan after this many
# VNS iterations without improvement. N=25, 30 early-deviation re-plans: patience 50 matched the full 2s plan in
# 30/30 at 0.6s mean (20: 0.25s but worse in 3/30); without it every re-plan burns the full 2s.
DAGGER = {"vns_s": EXPERT_VNS_S, "max_resolves": 10, "patience": 50}
# one log + results csv per run
RUN_NAME = f"{time.strftime('%Y%m%d_%H%M%S')}_{METHOD}_N{N}_P{P_N}_ep{N_EPISODES}"
LOG_DIR = PROJECT_ROOT / "logs" / "ddqn"
# ============================================================================


if __name__ == "__main__":
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    run_log = logging.FileHandler(LOG_DIR / f"{RUN_NAME}.log")
    run_log.setFormatter(FILE_FORMATTER)
    logger.addHandler(run_log)
    settings = {
        k: v
        for k, v in globals().items()
        if k.isupper() and k not in ("SCRIPT_DIR", "PROJECT_ROOT", "LOG_DIR", "FILE_FORMATTER", "MODEL_HYPERPARAMS")
    }
    logger.info(f"Run {RUN_NAME}\n" + "\n".join(f"  {k} = {v}" for k, v in settings.items()))

    rng = random.Random(SEED)
    if CACHE.exists():
        logger.info(f"Loading solved base day + disruptions from {CACHE}")
        base_env, base_plan, train, test = pickle.loads(CACHE.read_bytes())
    else:
        instance = load_instance(INSTANCE_NAME)
        all_airports = instance[2]  # one fixed airport list, so the model's input size fits every sampled schedule

        split_n = 10
        step = len(instance[0]) // split_n
        instance_splits = [instance[0][i * step : (i + 1) * step] for i in range(split_n)]
        instance = (instance_splits[2], *instance[1:])

        # base schedule: the airline's planned day, solved by VNS
        flights, fleet, _, dist = random_sample(instance, N, P_N, rng.randrange(10**9))
        logger.info(f"Base schedule: {N} flights, {P_N} planes, VNS {EXPERT_VNS_S}s")
        base_env, _, base_plan, _ = solve(flights, fleet, dist, all_airports, EXPERT_VNS_S)
        base_env.incumbent_plan = base_plan  # phase 1 teaches "keep the plan"; phase 2 teaches when to change it

        logger.info(f"Solving {N_TRAIN_DISRUPTIONS} + {N_TEST_DISRUPTIONS} disruptions with VNS ({EXPERT_VNS_S}s each)")
        args = (flights, base_plan, fleet, dist, all_airports, rng, EXPERT_VNS_S)
        train = [make_disruption(*args) for _ in range(N_TRAIN_DISRUPTIONS)]
        test = [make_disruption(*args) for _ in range(N_TEST_DISRUPTIONS)]
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_bytes(pickle.dumps((base_env, base_plan, train, test)))

    hp = {**MODEL_HYPERPARAMS["DOUBLE_DQN"], "gamma": GAMMA, "expert_bias_weight": EXPERT_BIAS_WEIGHT}
    logger.info(f"Hyperparameters: {hp}")
    agent = initialize_agent(base_env, DoubleDQNAgent, hp)
    train_start = time.perf_counter()
    logger.info("Phase 1: base schedule")
    train_on_instances(agent, [(base_env, base_plan)], N_BASE_EPISODES, EXPERT_DEMO_EVERY, rng)
    logger.info(f"Phase 2: disruptions ({METHOD})")
    train_on_instances(
        agent,
        [(env, vns_plan) for env, _, vns_plan, _, _ in train],
        N_EPISODES,
        EXPERT_DEMO_EVERY,
        rng,
        dagger=DAGGER if METHOD == "dagger" else None,
    )
    logger.info(f"Double DQN training time: {time.perf_counter() - train_start:.1f}s")

    results = pd.concat([evaluate(agent, train, "train"), evaluate(agent, test, "test")])
    results.insert(0, "method", METHOD)
    results.to_csv(LOG_DIR / f"{RUN_NAME}.csv", index=False)
    logger.info(
        "DDQN VS STALE / GREEDY / VNS (gap_closed: 1.0 = as good as VNS, 0 = as good as the stale plan)\n"
        + results.round(2).to_string(index=False)
    )
    cols = ["stale", "greedy", "vns", "ddqn", "gap_closed", "vns_s", "ddqn_s", "cancelled"]
    g = results.groupby("split")

    summary = g[cols].mean().round(2)
    # gap_closed per row explodes when VNS barely beats stale (tiny denominator); these don't:
    summary["gap_total"] = ((g.ddqn.sum() - g.stale.sum()) / (g.vns.sum() - g.stale.sum())).round(
        3
    )  # share of VNS's total improvement
    summary["gap_median"] = g.gap_closed.median().round(3)
    summary["beats_stale"] = g.apply(lambda d: f"{(d.ddqn > d.stale + 1e-6).sum()}/{len(d)}")
    logger.info("Summary (means, plus gap_total / gap_median / beats_stale)\n" + summary.to_string())
    plot_results(results, LOG_DIR / f"{RUN_NAME}.png")
    torch.save(agent.policy_net.state_dict(), LOG_DIR / f"{RUN_NAME}.pt")
    logger.info(f"Saved {LOG_DIR / RUN_NAME}.log, .csv, .png and .pt")
