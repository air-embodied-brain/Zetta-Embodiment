"""Report an authoritative terminal ink score as controller completion."""
from robots.arx.gateway.heartbeat_v3 import V3Planner


class WipeV3Planner(V3Planner):
    def failed(self, reason, *, handback=False):
        if reason == "stock_motion_environment_ended":
            evaluation = self.core().commit.private_evaluation["evaluation"]
            if evaluation["success"]:
                return self.advance(committed_stop={"phase": "complete",
                     "reason": "authoritative_ink_threshold_reached",
                     "evidence": evaluation["criteria"]})
        return super().failed(reason, handback=handback)
