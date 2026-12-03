def accept_trajectory(current_policy_version, trajectory_policy_version, max_staleness):
    """True iff current_policy_version - trajectory_policy_version <= max_staleness."""
    return current_policy_version - trajectory_policy_version <= max_staleness
    raise NotImplementedError

def split_resources(total_workers, rollout_fraction):
    """Return (rollout_workers, trainer_workers), each >=1 and summing to total_workers."""
    rollout_workers = min(max(round(total_workers * rollout_fraction), 1), total_workers - 1)
    trainer_workers = total_workers - rollout_workers
    return (rollout_workers, trainer_workers)
    raise NotImplementedError

""" New extension of Lab 3 """

def pop_next_trajectory(queue, current_version, max_staleness, now_ms, policy="fifo", freshness_weight=150.0, wait_weight=1.0):
    # which job we remove depends on the policy we are working with
    if policy == "fifo" or len(queue) <= 1:
        return queue.popleft()
    if policy == "lifo":
        return queue.pop()

    best_idx = 0
    best_score = -999999
    for idx, (ready_t, j) in enumerate(queue):
        age = current_version - j['policy_version']
        freshness_bonus = freshness_weight * max(0, (max_staleness + 1 - age))
        wait_ms = max(0.0, now_ms - ready_t)
        # scoring algorithm based on freshness and how long it has been waiting in queue
        score = freshness_bonus + wait_weight * wait_ms
        if score > best_score:
            best_score = score
            best_idx = idx

    item = queue[best_idx]
    del queue[best_idx]
    return item