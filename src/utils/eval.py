from src.utils.experiment_setup import replay_schedule_with_policy


def evaluate_schedule_with_env(
    schedule: list[dict],
    fleet: dict,
    dist_dict: dict,
    assigned_plane_by_flight_id: dict[int, str],
    penalty_per_min: float,
    use_clipping: bool,
) -> tuple[float, dict]:
    total_reward, breakdown_df = replay_schedule_with_policy(
        schedule=schedule,
        fleet=fleet,
        dist_dict=dist_dict,
        action_selector=lambda env, flight: env.planes.index(
            assigned_plane_by_flight_id.get(flight["id"], env.planes[0])
        ),
        penalty_per_min=penalty_per_min,
        use_clipping=use_clipping,
    )
    return float(total_reward), {
        "step_info": breakdown_df.to_dict("records"),
        "breakdown": breakdown_df,
        "env_reward": total_reward,
    }


def evaluate_double_dqn_with_env(
    agent,
    schedule: list[dict],
    fleet: dict,
    dist_dict: dict,
    penalty_per_min: float,
    use_clipping: bool,
    airports: list[str] | None = None,
):
    if hasattr(agent, "policy_net"):
        agent.policy_net.eval()

    def choose_action(env, _flight):
        state_tuple = env.get_vector_state()
        action_mask = env.get_action_mask() if getattr(agent, "use_action_masking", False) else None
        return agent.choose_action(state_tuple, action_mask=action_mask, use_epsilon=False)

    return replay_schedule_with_policy(
        schedule=schedule,
        fleet=fleet,
        dist_dict=dist_dict,
        action_selector=choose_action,
        penalty_per_min=penalty_per_min,
        use_clipping=use_clipping,
        airports=airports,
    )
