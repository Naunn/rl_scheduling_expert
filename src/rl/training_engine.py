"""Computational reinforcement learning training loop engines and weight serialization hooks."""

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.config import (
    EARLY_STOPPING_CONFIG,
    MODEL_HYPERPARAMS,
    MODEL_TRAINING_PARAMS,
    RL_TRAINING_CONFIG,
)
from src.rl.agent import DoubleDQNAgent
from src.rl.env import AirlineEnv, ClosestPlaneGreedySolver
from src.utils.logging import log_checkpoint, log_early_stop, log_progress, logger
from src.utils.optimal import OptimalBaselineSolver
from src.workspace.vns import VNS_TIME_LIMIT_S, plan_reward, policy_plan, vns


def get_model_filename(
    checkpoint_dir: Path,
    iteration: int,
    flights_count: int,
    cities_count: int,
    fleet_size: int,
    episodes: int,
    model_tag: str = "DQN",
) -> Path:
    """Standardized, sortable checkpoint path inside `checkpoint_dir` (normally a run's checkpoints/)."""
    return checkpoint_dir / (
        f"{model_tag.upper().replace(' ', '_')}_airline_"
        f"episodes{episodes}_flights{flights_count}_"
        f"cities{cities_count}_fleet{fleet_size}_"
        f"iter{iteration:03d}.pth"
    )


def initialize_agent(env, agent_cls, hyperparams) -> Any:
    """Instantiates the specified neural agent class using dimensions from the environment."""
    fleet_dim, flight_feature_dim = env.get_state_dim()
    return agent_cls(
        fleet_dim=fleet_dim,
        flight_feature_dim=flight_feature_dim,
        n_actions=env.n_actions,
        lr=hyperparams["lr"],
        gamma=hyperparams["gamma"],
        epsilon=hyperparams["init_epsilon"],
        epsilon_decay=hyperparams["epsilon_decay"],
        min_epsilon=hyperparams["min_epsilon"],
        batch_size=int(hyperparams["batch_size"]),
        tau=hyperparams["tau"],
        hidden_dim=int(hyperparams.get("hidden_dim", 256)),
        use_attention=bool(hyperparams.get("use_attention", True)),
        use_expert_bias=bool(hyperparams.get("use_expert_bias", False)),
        expert_bias_weight=float(hyperparams.get("expert_bias_weight", 0.1)),
        use_action_masking=bool(hyperparams.get("use_action_masking", True)),
        n_workers=len(env.planes),
        worker_dim=env.worker_dim if hyperparams.get("per_worker_head", True) else None,
    )


def reset_agent_exploration(agent, n_episodes: int, hyperparams: dict):
    """Resets the exploration decay schedule window profile for the active iteration."""
    init_eps, min_eps = hyperparams["init_epsilon"], hyperparams["min_epsilon"]
    agent.epsilon = max(agent.epsilon, init_eps)
    agent.epsilon_decay = (min_eps / init_eps) ** (1.0 / int(n_episodes * (2 / 3)))


def train_dqn_episode(agent, env, expert_plan: list[int] | None = None, dagger: dict | None = None) -> float:
    """Executes a single continuous experience collection phase episode loop step.

    With expert_plan (plan[i] = plane index for flight i) this is a demonstration episode: the agent
    flies the expert's plan and every transition is stored with its expert label. Otherwise the agent
    acts epsilon-greedy and transitions get expert label -1 (no imitation loss for them).

    With expert_plan and dagger={"vns_s": .., "max_resolves": ..} this is a DAgger episode (Ross, Gordon &
    Bagnell 2011): the agent follows its own greedy policy (no random exploration, as in DAgger), and every
    state it visits is labelled with the expert's choice there. When the agent leaves the current expert
    plan, VNS re-plans the remaining flights with the agent's choices so far frozen. After max_resolves
    re-plans, a further deviation ends labelling for that episode (label -1): the last plan no longer
    describes the state the agent is in, so its labels would be wrong.
    """
    state_tuple = env.get_vector_state(env.reset())
    action_mask = env.get_action_mask() if agent.use_action_masking else None
    done, episode_reward, scale = False, 0.0, RL_TRAINING_CONFIG["dqn_reward_scale"]
    if dagger is not None:
        plan, taken, resolves, labelled = list(expert_plan), [], 0, True

    while not done:
        if dagger is not None:
            i = env.current_f_idx
            expert_action = plan[i] if labelled else -1  # expert's choice in the state the agent is actually in
            action = agent.choose_action(state_tuple, action_mask=action_mask, use_epsilon=False)
            taken.append(action)
            if labelled and action != expert_action:  # left the expert's plan
                if resolves < dagger["max_resolves"]:  # re-plan the rest from where the agent is
                    plan, _, _ = vns(
                        env,
                        taken + plan[i + 1 :],
                        dagger["vns_s"],
                        None,
                        frozen=i + 1,
                        verbose=False,
                        patience=dagger.get("patience"),
                    )
                    resolves += 1
                    env.reset()  # VNS evaluates plans on env: restore the agent's position
                    for a in taken[:-1]:
                        env.step(a)
                else:
                    labelled = False  # plan is stale from here on: no labels rather than wrong ones
        elif expert_plan is not None:
            action = expert_action = expert_plan[env.current_f_idx]
        else:
            expert_action = -1
            action = agent.choose_action(
                state_tuple,
                action_mask=action_mask,
                use_epsilon=True,
            )
        next_raw_state, reward, done, _ = env.step(action)
        next_state_tuple = env.get_vector_state(next_raw_state)
        next_action_mask = env.get_action_mask(next_raw_state) if agent.use_action_masking else None

        agent.store_transition(
            *state_tuple,
            action,
            reward * scale,
            *next_state_tuple,
            done,
            action_mask,
            next_action_mask,
            expert_action,
        )
        agent.learn()

        state_tuple = next_state_tuple
        action_mask = next_action_mask
        episode_reward += reward

    agent.decay_epsilon()
    return episode_reward


def train_dqn_iteration(
    agent,
    train_env,
    n_episodes: int,
    iteration: int,
    early_stopping: bool = True,
    model_name: str = "DQN",
    training_name: str | None = None,
    verbose: bool = True,
    checkpoint_dir: Path | None = None,
    expert_plan: list[int] | None = None,  # given: used as-is instead of solving one on train_env
) -> list[float]:
    """Runs one training iteration of n_episodes; returns the per-episode rewards.

    `training_name` is the label shown on this agent's log lines (defaults to model_name). If
    checkpoint_dir is given, the best rolling-average policy (once epsilon is low enough) is saved
    there as best_<model>_iterNNN.pth.
    """
    scores = []
    start_time = time.time()
    log_interval: int = MODEL_TRAINING_PARAMS[model_name]["log_interval"]
    label = training_name or model_name

    if verbose:
        logger.info(f"  {label:<20} training {n_episodes} episodes (start eps {agent.epsilon:.3f})")

    best_rolling_profit = float("-inf")
    patience_counter = 0
    cfg = EARLY_STOPPING_CONFIG

    # Expert schedule for demonstration episodes, solved once per iteration (RL_TRAINING_CONFIG["expert"]).
    if not agent.use_expert_bias:
        expert_plan = None
    elif expert_plan is None:
        expert = RL_TRAINING_CONFIG["expert"]
        expert_plan = policy_plan(
            train_env, OptimalBaselineSolver() if expert == "optimal" else ClosestPlaneGreedySolver()
        )
        if expert == "vns":  # VNS is a local search: it improves the greedy plan, it can't start from nothing
            expert_plan, _, _ = vns(train_env, expert_plan, VNS_TIME_LIMIT_S, seed=None)
    demo_every = int(RL_TRAINING_CONFIG["expert_demo_every"])

    if verbose:
        expert_info = (
            f"expert {RL_TRAINING_CONFIG['expert']} (reward {plan_reward(train_env, expert_plan):,.0f}, "
            f"demo every {demo_every} eps, weight {agent.expert_bias_weight})"
            if expert_plan is not None
            else "expert off"
        )
        logger.info(
            f"  {label:<20} {type(agent).__name__} | attention {agent.policy_net.use_attention} | "
            f"masking {agent.use_action_masking} | lr {agent.optimizer.param_groups[0]['lr']} | "
            f"gamma {agent.gamma} | batch {agent.batch_size} | tau {agent.tau} | {expert_info}"
        )

    for ep in range(1, n_episodes + 1):
        if expert_plan is not None and (ep - 1) % demo_every == 0:
            train_dqn_episode(agent, train_env, expert_plan)  # demo reward is the expert's, not the agent's
            continue
        scores.append(train_dqn_episode(agent, train_env))

        if early_stopping and len(scores) >= cfg["rolling_window_size"]:
            current_rolling = float(np.mean(scores[-cfg["rolling_window_size"] :]))

            if current_rolling > (best_rolling_profit + cfg["improvement_threshold"]):
                best_rolling_profit = current_rolling
                patience_counter = 0
                if checkpoint_dir is not None and agent.epsilon <= cfg["min_epsilon_to_stop"]:
                    torch.save(
                        agent.policy_net.state_dict(),
                        checkpoint_dir / f"best_{model_name.lower()}_iter{iteration:03d}.pth",
                    )
                    log_checkpoint(label, best_rolling_profit, ep)
            elif agent.epsilon <= cfg["min_epsilon_to_stop"]:
                patience_counter += 1

            if patience_counter >= cfg["patience"]:
                log_early_stop(label, ep, n_episodes, cfg["patience"], best_rolling_profit)
                break

        if verbose and (ep == 1 or ep % log_interval == 0 or ep == n_episodes):
            window = min(log_interval, len(scores))
            eta_str = time.strftime(
                "%H:%M:%S",
                time.gmtime(int((n_episodes - ep) * ((time.time() - start_time) / ep))),
            )
            log_progress(label, ep, n_episodes, agent.epsilon, float(np.mean(scores[-window:])), window, eta_str)

    if verbose:
        logger.info(f"  {label:<20} done in {time.time() - start_time:.1f}s")
    return scores


def train_double_dqn_on_schedule(
    schedule: list[dict],
    fleet: dict,
    dist_dict: dict,
    penalty_per_min: float,
    use_clipping: bool,
    iter: int = 1,
    model_name: str = "DOUBLE_DQN",
    training_name: str | None = None,
    n_episodes: int | None = None,
    airports: list[str] | None = None,  # pass the instance's full list to reuse the model on other schedules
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
    agent = initialize_agent(env, DoubleDQNAgent, MODEL_HYPERPARAMS[model_name])
    episodes = n_episodes or MODEL_TRAINING_PARAMS[model_name]["n_episodes"]
    reset_agent_exploration(agent, episodes, MODEL_HYPERPARAMS[model_name])
    scores = train_dqn_iteration(
        agent,
        env,
        n_episodes=episodes,
        iteration=iter,
        model_name=model_name,
        training_name=training_name,
        verbose=True,
    )
    return agent, scores


def train_on_instances(
    agent, instances, n_episodes: int, demo_every: int, rng, log_every: int = 100, dagger: dict | None = None
) -> list[float]:
    """Each episode runs on a random (env, expert_plan) from `instances`; every demo_every-th one replays its
    expert plan. The others are the agent's own: unlabelled (behaviour cloning) or, with dagger=
    {"vns_s", "max_resolves"}, DAgger-labelled. All envs must share the state size."""
    reset_agent_exploration(agent, n_episodes, {"init_epsilon": agent.epsilon, "min_epsilon": agent.min_epsilon})
    scores, t0 = [], time.time()
    for ep in range(1, n_episodes + 1):
        env, expert_plan = instances[rng.randrange(len(instances))]
        demo = agent.use_expert_bias and (ep - 1) % demo_every == 0
        if demo:
            episode_reward = train_dqn_episode(agent, env, expert_plan)
        elif dagger and agent.use_expert_bias:
            episode_reward = train_dqn_episode(agent, env, expert_plan, dagger)
        else:
            episode_reward = train_dqn_episode(agent, env)
        if not demo:
            scores.append(episode_reward)
        if ep % log_every == 0:
            logger.info(
                f"  ep {ep:>5}/{n_episodes} | eps {agent.epsilon:.3f} | "
                f"avg reward (last {log_every}) {np.mean(scores[-log_every:]):>12,.0f} | {time.time() - t0:.0f}s"
            )
    return scores
