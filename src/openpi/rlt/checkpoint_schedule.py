"""Checkpoint selection shared by the online training entry points."""


def validate_schedule(mode, episodes, interval, *, allow_best=False):
    modes = {"evaluation", "all", "final"}
    if allow_best:
        modes.add("best_final")
    if mode not in modes:
        raise ValueError(f"checkpoint_mode must be one of {sorted(modes)}")
    if not isinstance(interval, int) or isinstance(interval, bool) or interval < 0:
        raise ValueError("checkpoint interval must be a nonnegative integer")
    if not isinstance(episodes, (tuple, list)) or any(
        not isinstance(ep, int) or isinstance(ep, bool) or ep <= 0 for ep in episodes
    ):
        raise ValueError("checkpoint_episodes must contain positive integers")
    if mode == "evaluation" and not episodes:
        raise ValueError("evaluation checkpoint mode requires checkpoint_episodes")


def should_save_episode(episode, mode, episodes, interval):
    if episode <= 0:
        return False
    if mode == "evaluation":
        return episode in episodes
    return mode == "all" and interval > 0 and episode % interval == 0
