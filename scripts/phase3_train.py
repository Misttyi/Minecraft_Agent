"""Train the local action branch without updating the inherited survival network."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from mc_rl.phase2_dagger.train import prepare_data
from mc_rl.phase2_dagger.evaluate import file_sha, write_json
from mc_rl.phase3_bc import ActionBC
from scripts.phase3_eval import OUT, PATHS

A2 = Path("evidence/agent2/phase3_skill_demos")
CONFIG = dict(seed=31037, batches=480, batch_size=32, lr=.002, interval=40,
              agent2="3de667ad82a6cc0ff158092442a0adc529d5158b",
              frozen=file_sha(PATHS["dagger12"]), auxiliary=1.5,
              criterion="mean(wood center within 8px,hunt peak within 8px,hunt action top1)")


def examples():
    sums = A2/"SHA256SUMS"
    assert file_sha(sums) == "bf26dc3854822f2e7969bb88ccd7d5d712bae6bd30a68ca995e356e0230e429e"
    expected = {p: h for h, p in (line.split(None, 1) for line in sums.read_text().splitlines())}
    for name in ["annotations.jsonl", "train.txt", "validation.txt", "train_mineral.txt",
                 "validation_mineral.txt"]:
        assert file_sha(A2/name) == expected[name]
    allowed = {}
    for part in ("train", "validation"):
        for suffix in ("", "_mineral"):
            for path in (A2/(part+suffix+".txt")).read_text().splitlines():
                assert path not in allowed
                allowed[path] = (part, bool(suffix))
                assert file_sha(path) == expected[str(Path(path).relative_to(A2).as_posix())]
    sources = {}
    counts = Counter()
    records = []
    used = set()
    for line in (A2/"annotations.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["frozen_ref"]:
            counts["existing"] += 1
            continue
        p, i = r["path"], r["row"]
        part = r["split"]
        assert allowed[p] == (part, r["resource_route_required"])
        assert (p,i) not in used and r["learnability"] == "current"
        used.add((p,i))
        if p not in sources:
            with np.load(p, allow_pickle=False) as z:
                sources[p] = dict(z)
        z = sources[p]
        a = r["expert_action"]
        assert z["labels"][i] == a and z["mask"][i,a]
        assert z["pov"][i].shape == (64,64,3) and z["vec"][i].shape == (67,)
        counts[part+"/"+r["condition"]+"/"+r["resource"]] += 1
        if r["skill_id"] != "hunting":
            continue  # Inventory transitions are deterministic. No mixed wood/ore labels.
        target = r["evidence"]["typed_target"]
        assert r["target_visible"] and not r["resource_route_required"]
        records.append((part, r["world_id"], p, i, 1, a, target["u"], target["v"],
                        z["pov"][i], z["mask"][i]))
    data, _, _ = prepare_data()
    for side, rows in data.rows.items():
        x = data.arrays[side]
        for i, (r, nxt) in enumerate(zip(rows, rows[1:])):
            if (r.action == 12 and r.fine == "gathering/harvest" and r.path == nxt.path
                    and nxt.row == r.row+1 and x["vec"][i+1,18] > x["vec"][i,18]):
                records.append((side, r.world, r.path, r.row, 0, 12, 31.5, 31.5,
                                x["pov"][i], x["mask"][i]))
    assert not {r[1] for r in records if r[0]=="train"} & {r[1] for r in records if r[0]=="validation"}
    write_json(OUT/"data.json", dict(agent2_counts=counts, checksums=file_sha(sums),
               columns=["split","world","path","row","route","macro","u","v"],
               examples=[r[:8] for r in records]))
    return records


def batch(records, side):
    cols = list(zip(*(r for r in records if r[0]==side)))
    return tuple(torch.as_tensor(np.array(v)) for v in (cols[8],cols[4],cols[9],cols[5],
                 list(zip(cols[6], cols[7]))))


@torch.no_grad()
def validate(model, valid):
    model.eval()
    x, c, m, a, xy = valid
    logits, maps = model(x,c,m)
    metrics = {}
    for branch, name in enumerate(("wood","hunt")):
        sub = c==branch
        grid = maps[sub,branch].flatten(1)
        high, k = grid.max(1)
        loc = torch.stack([k%16, k//16],1)*4
        close = (loc-xy[sub]).abs().amax(1)<=8
        metrics[name] = dict(n=int(sub.sum()), near=float(close.float().mean()),
                    action=float((logits[sub].argmax(1)==a[sub]).float().mean()),
                    median_peak=float(high.median()),
                    opposite_peak=float(maps[~sub,branch].flatten(1).amax(1).median()))
    score = (metrics["wood"]["near"]+metrics["hunt"]["near"]+metrics["hunt"]["action"])/3
    return dict(score=score, **metrics)


def train():
    torch.manual_seed(CONFIG["seed"])
    torch.set_num_threads(3)
    write_json(OUT/"config.json", CONFIG)
    records = examples()
    x, c, m, a, xy = batch(records, "train")
    valid = batch(records, "validation")
    model = ActionBC()
    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, CONFIG["batches"])
    axis = torch.arange(16)*4
    gy, gx = torch.meshgrid(axis,axis,indexing="ij")
    best = -1
    history = []
    losses = []
    for step in range(1,CONFIG["batches"]+1):
        model.train()
        i = torch.randint(len(x), (CONFIG["batch_size"],))
        img, route, act, pos = x[i].float(), c[i], a[i], xy[i].float()
        flip = torch.rand(len(i))<.5
        img[flip] = img[flip].flip(2)
        pos[flip,0] = 63-pos[flip,0]
        mirror = flip & ((act==4)|(act==5))
        act[mirror] = 9-act[mirror]
        shift = torch.randint(-11,12,(len(i),2))
        shift = torch.where(((pos+shift>=2)&(pos+shift<=61)).all(1,keepdim=True),shift,0)
        # Spatial supervision can translate. Macro CE needs the original alignment.
        shift[:len(i)//2] = 0
        pos += shift
        v = torch.arange(64)
        img = img[torch.arange(len(i))[:,None,None],
                  (v[None,:,None]-shift[:,1,None,None]).clamp(0,63),
                  (v[None,None,:]-shift[:,0,None,None]).clamp(0,63)]
        img *= .77+.46*torch.rand(len(i),1,1,1)
        img += torch.randn(len(i),1,1,3)*4
        logits, fields = model(img.clamp(0,255), route, m[i])
        d2 = (gx-pos[:,0,None,None])**2+(gy-pos[:,1,None,None])**2
        target = torch.zeros_like(fields)
        target[torch.arange(len(i)),route] = (-d2/58).exp()
        spatial = F.binary_cross_entropy_with_logits(fields,target,pos_weight=torch.tensor(20.))
        ce = F.cross_entropy(logits[:len(i)//2],act[:len(i)//2])
        loss = ce + CONFIG["auxiliary"]*spatial
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append([float(loss),float(ce),float(spatial)])
        if step % CONFIG["interval"] == 0:
            row = dict(step=step, losses=np.mean(losses,0).tolist(), **validate(model,valid))
            losses.clear()
            print(row,flush=True)
            history.append(row)
            if row["score"] > best:
                best = row["score"]
                choice = row
                torch.save(dict(model=model.state_dict(), step=step,
                                frozen=CONFIG["frozen"]), OUT/"bc.pt")
    write_json(OUT/"training.json",dict(history=history, selected=choice,
               sha256=file_sha(OUT/"bc.pt"), updates=step, train=len(x), validation=len(valid[0])))


if __name__ == "__main__":
    train()
