"""Short real student roll-ins with independent query and control budgets."""
import sys
import numpy as np

from mc_rl.macros import MACRO_INDEX
from mc_rl.phase2_dagger.collector import DaggerCollector, collect_episode, _priv_summary
from mc_rl.phase2_dagger.conditions import validate_current_proposal
from mc_rl.phase2_dagger.constants import RUN, ROOT, M13_HASHES, CHECKPOINT_SHA256, WEIGHTS
from mc_rl.phase2_dagger.evaluate import read_json, write_json, file_sha, load_arm

OUT = RUN.parent / "phase2_dagger_1_2"
OLD = RUN / "round_01"
PREV = OLD / "conditional/bc.pt"
SPEC = dict(base="124bcf3630ff19df0edaa8cdc7b673a92aa679b5", manager=M13_HASHES,
            agent2="144db42a917aef2a197ea3ae5a48f00aa6ccdd00",
            collection=list(range(91032501, 91032506)), ticks=5000, macros=400,
            max_interventions=32, gap=3, inherited=dict(decisions=10031, episodes=4),
            held_out=[91032601, 91032602, 91032603], evaluation_ticks=23800,
            evaluation_macros=3000, hashes={
                "runs/bc/phase1_1_bc/conditional/bc.pt": CHECKPOINT_SHA256,
                PREV.relative_to(ROOT).as_posix(): "ff2cbe7ded58428ec9f9d1f57fc95375bb060926d9f47078d6a55e9218add396",
                "evidence/agent2/phase2_expert_followup/corrections.py": "b65f511767ab0c07d11d08344761112069e3a31065d7933b0eb3a3d39ab1a8f0",
                "evidence/agent2/phase2_expert_followup/typed_privileged.py": "c4439030cb94ed3d62d66477978d5a5b99ce28d7307b51eaae846479d51c8786",
                "evidence/agent2/phase2_completion/expert.py": "fbadf46930defbe12fbdb33bc8efb52919d140e48f76fd91edec0daee06c70f1",
                (OLD / "data/dagger.npz").relative_to(ROOT).as_posix(): "b66049da4f5da7eea0509168bcc697154bf181e0e779631e0a5115d2408d4e3e"})


class ShortCollector(DaggerCollector):
    def _intercept(self, observation, obs, projected, state, log, executed, action, source):
        condition = log.get("actual_condition")
        if source != "bc":
            return action, source
        self._bc_boundaries += 1
        if condition not in self.target_conditions:
            return action, source
        self._in_scope_boundaries += 1
        row = self._new_record(observation, log, MACRO_INDEX[action], int(log["tick"]))
        priv, q = self.teacher.query(observation, obs, state, condition, row["effective_mask"], action)
        name = q.get("action")
        row.update(query=dict(method=q.get("method"), expert_action_name=name, proposal=q),
                   priv_before=_priv_summary(priv), label_basis=q.get("reason"),
                   correction_kind=q.get("kind"), expert_action=MACRO_INDEX.get(name))
        ok, reason = validate_current_proposal(condition, q, priv, row)
        self.records.append(row)
        self._cooldown = max(0, self._cooldown - 1)
        # Leave a subset of disagreements under student control for shadow labels.
        if not ok or self._cooldown or self._expert_episode >= SPEC["max_interventions"] or (
                q.get("kind") == "log_block" and name != "chop" and row["step"] % 3 == 0):
            row.update(eligibility="shadow" if ok else "diagnostic", rejection_reason=reason,
                       executed_source="bc", executed_action=row["student_action"])
            if not ok:
                self._rejected[reason] += 1
            return action, source
        row.update(executed_action=MACRO_INDEX[name], executed_action_name=name,
                   executed_source="expert", eligibility="pending")
        self._expert_episode += 1
        self._approach_episode += int(q["kind"] == "log_block" and name != "chop")
        self._expert_total += 1
        self._cooldown = SPEC["gap"]
        self._has_intervened = True
        self._last_intervention_id = row["row_id"]
        self._pending = row
        return name, "expert"

    def _finalize_boundary(self, observation, state, terminal):
        super()._finalize_boundary(observation, state, terminal)
        if self.records and self.records[-1]["tick_after"] is None:
            self.records[-1].update(tick_after=int(self.agent.mem.ticks),
                                    state_after=self._state_projection(observation),
                                    terminated=bool(terminal))


def collect():
    from mc_rl.phase2_dagger.collector import _dump_jsonl_gz
    roster = read_json(RUN / "locks/seed_roster.json")
    seeds = SPEC["collection"] + SPEC["held_out"]
    assert len(set(seeds)) == len(seeds) and not set(seeds).intersection(
        roster["collection"] + roster["evaluation"] + roster["excluded"])
    assert read_json(RUN / "result.json")["active_training_used"] == SPEC["inherited"]
    for path, sha in {**SPEC["hashes"], **M13_HASHES}.items():
        assert file_sha(ROOT / path) == sha, path
    folder = OUT / "collection"
    folder.mkdir(parents=True, exist_ok=True)
    config = OUT / "protocol.json"
    if config.exists() and read_json(config) != SPEC:
        raise ValueError("configuration mismatch")
    write_json(config, SPEC)
    for seed in SPEC["collection"]:
        base = folder / ("seed_%d" % seed)
        if base.with_suffix(".launch.json").exists():
            continue
        c = ShortCollector(load_arm(PREV))
        c.decision_limit = SPEC["macros"]
        write_json(base.with_suffix(".launch.json"), dict(seed=seed, max_decisions=c.decision_limit,
                                                         config=file_sha(config)))
        r = collect_episode(folder, seed, SPEC["ticks"], c.decision_limit, c,
                            config_sha=file_sha(config))
        # Each query references the exact POV by index, with vec and both masks inline.
        for row in c.records:
            row.pop("pov")
            i = row["step"]
            row["window"] = [dict(tick=b["tick"], action=b.get("action"), source=b.get("source"),
                                  state=b["state"]) for b in c.boundaries[i+1:i+5]]
        _dump_jsonl_gz(base.with_suffix(".queries.jsonl.gz"), c.records, full_arrays=True)
        print(r, flush=True)
        if r["error"]:
            raise RuntimeError(r["error"])


if __name__ == "__main__":
    collect()
