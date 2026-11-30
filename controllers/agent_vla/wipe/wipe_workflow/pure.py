"""Pure baseline uses the same committed-frame gateway without handoffs."""
def factory():
    def always_continue(commit, observation, target):
        return None
    return always_continue
