"""A paired control arm that observes each commit without requesting motion."""
def factory():
    def evaluate(commit, observation, target):
        return None
    return evaluate
