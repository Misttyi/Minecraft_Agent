"""Current-frame Agent 2 experts, imported only by the DAgger collector."""

from evidence.agent2.phase2_completion import expert
from evidence.agent2.phase2_expert_followup.corrections import CorrectionExpert
from evidence.agent2.phase2_expert_followup.typed_privileged import install
from mc_rl.privileged import extract


class TeacherSidecar:
    def __init__(self):
        install()
        self.wood = CorrectionExpert()

    def query(self, raw, obs, state, condition, mask, student):
        priv = extract(raw)
        if not priv or priv.get("grid") is None:
            return priv, dict(action=None, reason="public_evidence_missing")
        pov = obs["pov"]
        if condition == "combat/retreat":
            proposal = expert.retreat(state, priv, pov, mask)
            return priv, dict(proposal, method="phase2_completion.expert.retreat",
                              diagnostic_only=True)
        if condition in ("goal:gathering", "gathering/pickup"):
            proposal = expert.pickup(state, priv, pov, mask, condition)
            if expert.pickup_failure(student, proposal, state, priv, ()):
                return priv, dict(proposal, method="phase2_completion.expert.pickup")
            if condition == "gathering/pickup":
                return priv, dict(proposal, action=None, method="phase2_completion.expert.pickup",
                                  reason=proposal["reason"] if not proposal["action"]
                                  else "student_failure_unverified")
        if condition.startswith("recovery/"):
            if condition == "recovery/restore_air" and state["air"] < 290:
                return priv, dict(action="forward_jump", kind="restore_air",
                                  method="standard_air_recovery", reason="low_air")
            # A stuck count alone does not justify a specific escape direction.
            return priv, dict(action=None, reason="public_evidence_missing")
        proposal = self.wood.query(state, priv, pov, mask,
                                   "goal:gathering" if condition == "goal:navigation" else condition)
        if condition == "goal:navigation" and proposal.get("action") == "chop":
            proposal = dict(proposal, action=None, reason="condition_mismatch")
        return priv, dict(proposal, method="phase2_expert_followup.CorrectionExpert.query")
