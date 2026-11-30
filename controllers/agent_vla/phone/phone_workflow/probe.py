"""Exercise one bound translation before contact in the isolated smoke run."""
def factory():
    def evaluate(commit, observation, target):
        if observation["step_index"] != 30:
            return None
        return {"role": "contact", "motion": {
            "delta_xyz_m": [0, .004, 0], "frame": "world", "speed_m_s": .02}}
    return evaluate
