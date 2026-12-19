"""Improvement MDP: repair an existing plan with swaps / relocations / cancellations.

A cursor walks the flights once. At flight i the action is the assignment wanted for it
(a plane index, or AirlineEnv.cancel_action), so a VNS plan is directly the expert label sequence:
  - same as now                      -> keep
  - plane p, and p flies a later flight j within SWAP_WINDOW_MIN -> swap: i gets p, j gets i's plane
  - otherwise                        -> relocate i to p (or cancel / un-cancel it)
Reward = change in the plan's total AirlineEnv reward, so the episode return = final - initial plan reward.
Same interface as AirlineEnv (reset / step / get_vector_state / get_action_mask / get_state_dim /
n_actions / current_f_idx), so DoubleDQNAgent and train_dqn_iteration work unchanged.
"""

import numpy as np

from src.rl.env import AirlineEnv
from src.workspace.vns import SWAP_WINDOW_MIN, plan_reward


class RepairEnv:
    def __init__(self, base: AirlineEnv, initial_plan: list[int]):
        self.n_actions = base.n_actions
        self.window = base.flight_window_size
        self.planes, self.worker_dim = base.planes, base.worker_dim  # fleet vector starts with base's plane blocks
        self.load(base, initial_plan)

    def load(self, base: AirlineEnv, initial_plan: list[int]):
        """Switch to another disruption scenario (same fleet, airports and flight count -> same state size)."""
        self.base, self.flights, self.initial_plan = base, base.flights, tuple(initial_plan)
        return self.reset()

    def reset(self):
        self.plan, self.current_f_idx = self.initial_plan, 0
        self.total = plan_reward(self.base, list(self.plan))
        return (self.plan, 0)

    def apply(self, plan: tuple, i: int, target: int) -> tuple:
        new, current = list(plan), plan[i]
        if target != current:
            new[i] = target
            if current != self.base.cancel_action and target != self.base.cancel_action:
                for j in range(i + 1, len(new)):
                    if self.flights[j]["start"] - self.flights[i]["start"] > SWAP_WINDOW_MIN:
                        break
                    if new[j] == target:
                        new[j] = current  # swap partner
                        break
        return tuple(new)

    def step(self, action: int):
        self.plan = self.apply(self.plan, self.current_f_idx, action)
        new_total = plan_reward(self.base, list(self.plan))
        reward, self.total = new_total - self.total, new_total
        self.current_f_idx += 1
        done = self.current_f_idx >= len(self.flights)
        return (self.plan, self.current_f_idx), reward, done, {"plan_reward": new_total}

    def get_vector_state(self, raw_state=None):
        plan, i = raw_state if raw_state is not None else (self.plan, self.current_f_idx)
        # fleet state right before flight i under the current plan
        self.base.reset()
        for a in plan[: min(i, len(plan))]:
            self.base.step(a)
        fleet, flights = self.base.get_vector_state()
        # + one-hot of the current assignment of the next `window` flights (what the agent may change)
        assigned = np.zeros((self.window, self.n_actions), dtype=np.float32)
        for k, a in enumerate(plan[i : i + self.window]):
            assigned[k, a] = 1.0
        return np.concatenate([fleet, assigned.ravel()]), flights

    def get_state_dim(self):
        fleet_dim, flight_dim = self.base.get_state_dim()
        return fleet_dim + self.window * self.n_actions, flight_dim

    def get_action_mask(self, raw_state=None):
        return np.ones(self.n_actions, dtype=np.bool_)
