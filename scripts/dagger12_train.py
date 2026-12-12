"""CBC1.1 warm start. Only two existing condition embeddings get gradients."""
from collections import Counter
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from mc_rl.phase2_dagger.train import (
    _batch, load_frozen_model, prepare_data, load_dagger, frozen_validation,
    validation_points, primary_score,
)
from mc_rl.phase2_dagger.conditions import old_row_slice
from scripts.dagger12_collect import OUT, OLD, PREV, write_json, read_json, file_sha

MODEL = OUT / "conditional"
CONFIG = dict(epochs=8, batch=128, seed=3312, lr=.003, optimizer="Adam",
              active=["goal:gathering", "goal:navigation"], replay="all eligible target rows once per epoch",
              weights=dict(old=1., intervention=5., shadow=3., offline=3., inherited=4., agreement=2.),
              anchor_kl=2., teacher_kl=1., harvest_kl=5.,
              rank="fewest excess lost hits (harvest>1, navigation>5), highest primary, lowest correction NLL, earliest")


def rank(row):
    return (row["excess_drop"], -row["primary"], row["correction_nll"], row["epoch"])


def main():
    global MODEL
    parser = argparse.ArgumentParser()
    parser.add_argument('--focus', action='store_true')
    focus = parser.parse_args().focus
    first = MODEL
    if focus:
        MODEL = OUT / 'focus'
        CONFIG.update(epochs=6, lr=.004, anchor_kl=.8, teacher_kl=2., harvest_kl=6.,
                      weights=dict(old=.25, intervention=12., shadow=7., offline=7., inherited=10., agreement=3.),
                      start=file_sha(first / 'bc.pt'), harvest_replay_weight=.5)
    torch.set_num_threads(2)
    rng = np.random.default_rng(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])
    data, routes, vocab = prepare_data()
    model, names, ids, base_cp = load_frozen_model()
    teacher, _, _, _ = load_frozen_model()
    teacher.load_state_dict(torch.load(PREV, map_location="cpu", weights_only=True)["model"])
    teacher.eval().requires_grad_(False)
    model.eval().requires_grad_(False)
    if focus:
        model.load_state_dict(torch.load(first / "bc.pt", map_location="cpu", weights_only=True)["model"])
    embedding = model.condition.weight
    embedding.requires_grad_(True)
    active = [ids[c] for c in CONFIG["active"]]
    protected = [cid for cid in names if cid not in active]
    optim = torch.optim.Adam([embedding], lr=CONFIG["lr"])
    manifest = read_json(OUT / "data/manifest.json")
    path = OUT / "data/dagger.npz"
    assert file_sha(path) == manifest["data_sha256"] and ids == manifest["conditions"]
    dagger = load_dagger(path)
    meta = manifest["rows"]
    seq, slices, sources = [], [], []
    for i, row in enumerate(data.rows["train"]):
        for c in CONFIG["active"]:
            if c in data.eligible["train"][i]:
                seq.append(("old", i, ids[c]))
                slices.append(old_row_slice(row) if c == "goal:gathering" else c)
                sources.append("old")
    old_n = len(seq)
    for i, r in enumerate(meta):
        assert ids[r["actual_condition"]] in active
        seq.append(("dagger", i, ids[r["actual_condition"]]))
        slices.append(r["slice"])
        sources.append(r["source"])
    MODEL.mkdir(parents=True, exist_ok=False)
    write_json(MODEL / "config.json", dict(CONFIG, data_sha256=file_sha(path), counts=Counter(sources),
               train_size=len(data.rows["train"]), replay_slices=Counter(slices[:old_n]),
               sampling_order="numpy default_rng permutation of replay then manifest each epoch"))
    write_json(OUT / "data/replay.json", seq[:old_n])
    points = validation_points(data, vocab)
    anchor, _, _, _ = load_frozen_model()
    base = frozen_validation(anchor.eval(), data, routes, names, points)
    prev = frozen_validation(teacher, data, routes, names, points)
    write_json(MODEL / "reference.json", dict(cbc=base, dagger11=prev))
    # Encode the unchanged input once. All logits use the original effective mask.
    cached = []
    with torch.no_grad():
        for start in range(0, len(seq), CONFIG["batch"]):
            obs, cond, labels = _batch(data, routes, names, dagger, seq, start, CONFIG["batch"], "cpu")
            assert obs["mask"].gather(1, labels[:, None]).all()
            x = torch.cat([model.pov(obs["pov"]), model.vec(obs["vec"])], -1)
            cached.append((x, cond, labels, obs["mask"], anchor(obs, cond).softmax(1),
                           teacher(obs, cond).softmax(1)))
    x, cond, labels, masks, ref, soft = [torch.cat(col) for col in zip(*cached)]
    weights = torch.tensor([CONFIG["weights"][s] for s in sources])
    harvest = torch.tensor([s.endswith("/harvest") for s in slices])
    replay = torch.arange(len(seq)) < old_n
    if focus:
        weights[replay & harvest] = CONFIG["harvest_replay_weight"]
    corrections = torch.tensor([s not in ("old", "agreement") for s in sources])

    def logits(j):
        features = torch.cat((x[j], model.condition(cond[j])), -1)
        return model.trunk(features).masked_fill(~masks[j], -1e8)

    history, updates = [], 0
    for epoch in range(1, CONFIG["epochs"] + 1):
        total = 0.
        batches = np.array_split(rng.permutation(len(seq)), int(np.ceil(len(seq) / CONFIG["batch"])))
        for indices in batches:
            j = torch.as_tensor(indices)
            logp = logits(j).log_softmax(1)
            nll = F.nll_loss(logp, labels[j], reduction="none")
            kl = F.kl_div(logp, ref[j], reduction="none").sum(1)
            distill = F.kl_div(logp, soft[j], reduction="none").sum(1)
            anchor = torch.where(harvest[j], CONFIG["harvest_kl"], CONFIG["anchor_kl"])
            loss = ((weights[j] * nll).sum() / weights[j].sum()
                    + (replay[j] * (anchor * kl + (~harvest[j]) * CONFIG["teacher_kl"] * distill)).mean())
            assert torch.isfinite(loss)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            assert not embedding.grad[protected].any()
            optim.step()
            updates += 1
            total += loss.item() * len(j)
        assert torch.equal(embedding[protected], base_cp["model"]["condition.weight"][protected])
        with torch.no_grad():
            nll = F.cross_entropy(logits(slice(None)), labels, reduction="none")
        val = frozen_validation(model, data, routes, names, points)
        drops = {g: base["metrics"][g]["hits"] - val["metrics"][g]["hits"]
                 for g in ["goal:gathering/harvest", "goal:navigation"]}
        pt = MODEL / ("epoch_%02d.pt" % epoch)
        torch.save(dict(model=model.state_dict(), conditions=names, updates=updates, epoch=epoch), pt)
        row = dict(epoch=epoch, updates=updates, loss=total/len(seq), bc_nll=nll[replay].mean().item(),
                   correction_nll=nll[corrections].mean().item(), primary=primary_score(val),
                   excess_drop=max(0, drops["goal:gathering/harvest"]-1)+max(0, drops["goal:navigation"]-5),
                   drops=drops, sha256=file_sha(pt), counts=Counter(sources),
                   correction_share=corrections.float().mean().item(),
                   correction_weight_share=(weights[corrections].sum()/weights.sum()).item())
        print(row, flush=True)
        history.append(row)
        write_json(MODEL / ("validation_%02d.json" % epoch), val)
        write_json(MODEL / "history.json", history)
    selected = min(history, key=rank)
    (MODEL / "bc.pt").write_bytes((MODEL / ("epoch_%02d.pt" % selected["epoch"])).read_bytes())
    write_json(MODEL / "selected.json", selected)
    print("selected", selected["epoch"])
    if focus:
        best = min((first, MODEL), key=lambda d: rank(read_json(d / "selected.json")))
        final = read_json(best / "selected.json")
        write_json(OUT / "selection.json", dict(final, stage=best.name, total_updates=updates +
                   read_json(first / "history.json")[-1]["updates"], lineage_updates=final["updates"] +
                   (read_json(first / "selected.json")["updates"] if best == MODEL else 0)))
        (OUT / "bc.pt").write_bytes((best / "bc.pt").read_bytes())


if __name__ == "__main__":
    main()
