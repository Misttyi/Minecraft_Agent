"""Matched course evaluation with standard observations and TaskTracker."""
import gzip
import json
import sys
from collections import Counter

from mc_rl.features import snapshot, EpisodeMemory
from mc_rl.macros import MACRO_INDEX, action_mask
from mc_rl.tasks import TASK_NAMES, TASK_INDEX, get_task, TaskTracker
from mc_rl.phase2_dagger.constants import ROOT
from mc_rl.phase2_dagger.evaluate import write_json, read_json, file_sha
from scripts.dagger12_eval import load_dagger12, PATHS

OUT = ROOT / "runs/bc/phase3_skills"
ROSTER = [(name, 97351001+i) for i, name in enumerate(TASK_NAMES)]
ROSTER += [(name, 97351101+i) for i, name in enumerate(("hunt", "eat", "torch", "survive_day"))]


PILOT = [(name, 97352001+i) for i, name in enumerate(("hunt","eat","torch","nightfall"))]


def player(arm, task):
    if arm == "base":
        agent = load_dagger12()
        agent.task = task
        agent.task_index = TASK_INDEX[task]
    else:
        from mc_rl.phase3 import load_phase3
        agent = load_phase3(task,followup=arm=="followup")
    agent.decision_limit = 4000
    return agent


def episode(arm, name, seed, *, dest=OUT, factory=None, diagnostics=None):
    from survive_day import make_env
    from survive_day.eval import AgentEnvView

    directory = dest / "eval" / arm / ("%s_%d" % (name, seed))
    directory.mkdir(parents=True, exist_ok=True)
    report = directory / "result.json"
    if report.exists():
        return read_json(report)
    launch = directory / "launch.json"
    if launch.exists():
        # First tools episode died before the original loop handled life=0.
        if (arm, name, seed) != ("base", "tools", 97351004):
            raise ValueError("Do not repeat an unfinished launch")
        with gzip.open(directory/"macros.jsonl.gz", "rt") as f:
            rows = [json.loads(line) for line in f]
        assert rows[-1]["life"] == 0 and all(r["score"] == 0 for r in rows)
        result = read_json(launch)
        result.update(decisions=len(rows), ticks=rows[-1]["end"], score=0, success=False,
                      milestones={}, first={}, life=0, alive=False, illegal=None,
                      actions=Counter(r["macro"] for r in rows),
                      partial="Last TaskTracker score from terminal trace. No final summary.")
        write_json(report, result)
        return result
    task = get_task(name)
    agent = player(arm, name) if factory is None else factory(name)
    path = PATHS["dagger12"] if arm == "base" else dest / "bc.pt"
    cost = dict(arm=arm, task=name, seed=seed, repeat=8, horizon=task.horizon,
                weights=file_sha(path), launches=1, decisions=0, ticks=0)
    write_json(launch, cost)
    print("MineRL", arm, name, seed, flush=True)
    if diagnostics is not None:
        make_env = diagnostics.factory
    env = make_env(seed, action_repeat=8, strip_reward=True, resolution=(64, 64))
    try:
        view = AgentEnvView(env)
        raw = env.reset()
        mem = EpisodeMemory()
        t = TaskTracker(task)
        t.start(snapshot(raw, mem), mem)
        tick = last = illegal = 0
        done = False
        counts = Counter()
        phases = Counter()
        milestones = {}
        with gzip.open(directory / "macros.jsonl.gz", "wt") as trace:
            while True:
                before = snapshot(raw, mem)
                if not done:
                    public = raw if diagnostics is None else diagnostics.split(raw, tick, mem)
                    action = agent(public, view, tick=tick)
                    if action is None:
                        raise RuntimeError("premature agent termination")
                    raw, _, done, info = env.step(action)
                    tick = int(info["survival_steps"])
                    observed = snapshot(raw, mem)
                    done = done or not observed["alive"] or observed["life"] <= 0
                item = action.get("place")
                after = snapshot(raw, mem)
                if item and after.get(item, 0) < before.get(item, 0):
                    if item in ("dirt", "cobblestone") and agent.pending == "seal_above":
                        mem.sealed += 1
                    elif item == "crafting_table":
                        mem.place_table(before)
                if agent.queue and not done:
                    # The agent can preempt a queued macro at danger or dig depth.
                    air, life = after["air"], after["life"]
                    from mc_rl.survival_manager import CONFIG
                    preempt = ((air <= CONFIG["air_critical"] or before["life"]-life >= CONFIG["damage_drop"])
                               and agent._decision.skill_id not in ("recovery", "combat"))
                    depth = agent._shaft_depth({"pos": [after[k] for k in ("x","y","z")]}) if (
                        agent.pending == "dig_down" and agent._dig_origin is not None) else None
                    if not preempt and (depth is None or depth < CONFIG["depth_min"]):
                        continue
                b = agent.boundaries[-1]
                if b["tick"] != last:
                    raise ValueError(("misaligned macro", last, b["tick"]))
                macro = b["action"]
                if diagnostics is not None:
                    diagnostics.close_macro(last, tick, b, raw, mem)
                mem.ticks = tick
                mem.decisions += 1
                mem.last_macro = macro
                mem.observe(snapshot(raw, mem))
                state = snapshot(raw, mem)
                if not info.get("alive", True) or state["life"] <= 0:
                    state["alive"] = 0.
                final = done or tick >= task.horizon
                t.update(state, macro, tick-last, final=final)
                if not final and task.stop_on_success and t.complete:
                    final = True
                    t.update(state, "noop", 0, final=True)
                idx = MACRO_INDEX[macro]
                illegal += int(not b["course_mask"][idx] or not b["effective_mask"][idx])
                counts[macro] += 1
                phase = b.get("phase3") or b["requested"].reason
                phases[phase] += 1
                for k in ("log","wooden_sword","wooden_pickaxe","meat","coal","torch"):
                    if state[k] > 0:
                        milestones.setdefault(k, tick)
                trace.write(json.dumps(dict(start=last, end=tick, macro=macro, phase=phase,
                           source=b["source"], condition=b.get("actual_condition"), score=t.score,
                           grid=b.get("grid"), pitch=state["pitch"], sky=state["sky"],
                           legal=bool(b["course_mask"][idx] and b["effective_mask"][idx]),
                           life=state["life"], food=state["food"], hand=state["hand"],
                           inventory={k:state[k] for k in ("log","planks","stick","meat","coal","torch",
                                                         "wooden_sword","wooden_pickaxe","cobblestone")},
                           pos=[state[k] for k in ("x","y","z")]), default=float)+"\n")
                last = tick
                cost.update(decisions=mem.decisions, ticks=tick)
                if mem.decisions % 100 == 0:
                    write_json(launch, cost)
                if final:
                    break
        assert mem.decisions == len(agent.macros)
        result = dict(t.summary(), **{k:v for k,v in cost.items() if k!="task"},
                      first=milestones, actions=counts, phases=phases, illegal=illegal,
                      alive=bool(state["alive"]), life=state["life"], food=state["food"])
        write_json(launch, cost)
        write_json(report, result)
        print(arm, name, seed, t.score, t.success, tick, t.done, flush=True)
        return result
    finally:
        env.close()


def main(arm):
    from survive_day.survive_specs import require_java8
    require_java8()
    assert arm in ("base","candidate","followup")
    assert len(set(s for _,s in ROSTER+PILOT)) == len(ROSTER+PILOT)
    roster = read_json(ROOT/"runs/bc/phase2_dagger_1_1/locks/seed_roster.json")
    assert not set(s for _,s in ROSTER+PILOT).intersection(sum(roster.values(), []))
    runs = PILOT if arm=="followup" else ROSTER
    write_json(OUT / ("eval/pilot.json" if arm=="followup" else "eval/roster.json"), runs)
    for task, seed in runs:
        episode(arm, task, seed)


if __name__ == "__main__":
    main(sys.argv[1])
