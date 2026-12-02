"""Check exported checkpoint logits against an unmodified course checkout.

Both implementations run in separate processes to avoid mixing their mc_rl modules.
This verifies model forward compatibility on demonstration observations; it does
not replace the course evaluate(agent) integration test or real-game evaluation.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def worker(code_root, checkpoint, obs_path, result_path, upgrade):
    sys.path.insert(0, str(code_root))
    import torch
    from mc_rl.models import load_checkpoint, to_tensors

    torch.set_num_threads(4)
    with np.load(obs_path) as data:
        obs = {key: data[key] for key in ("vec", "pov", "mask")}
    if code_root != ROOT:
        from mc_rl.features import vector_size
        from mc_rl.macros import NUM_MACROS
        obs["vec"] = np.pad(obs["vec"], ((0, 0), (0, max(0, vector_size() - obs["vec"].shape[1]))))
        obs["mask"] = np.pad(obs["mask"], ((0, 0), (0, max(0, NUM_MACROS - obs["mask"].shape[1]))))
    model, _ = load_checkpoint(str(checkpoint), device="cpu", upgrade=upgrade)
    model.eval()
    with torch.no_grad():
        logits, value = model(to_tensors(obs, "cpu"))
    np.savez_compressed(result_path, logits=logits.numpy(), value=value.numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course-root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", nargs=4, metavar=("CODE_ROOT", "OBS", "RESULT", "UPGRADE"))
    args = parser.parse_args()
    course = args.course_root.resolve()
    source, export = args.source.resolve(), args.export.resolve()
    if args.worker:
        code_root, obs, result, upgrade = args.worker
        worker(Path(code_root).resolve(), export if upgrade != "old" else source,
               obs, result, upgrade == "true")
        return
    if course == ROOT or not (course / "mc_rl/models.py").is_file():
        parser.error("--course-root must point to a separate course checkout")

    sys.path.insert(0, str(ROOT))
    from mc_rl.imitation import load_demos
    paths = (ROOT / "runs/demo/foraging_v3/validation.txt").read_text(encoding="utf-8").splitlines()
    data = load_demos([str(ROOT / path) for path in paths])
    indices = np.linspace(0, len(data["labels"]) - 1, 107, dtype=int)
    with tempfile.TemporaryDirectory(prefix="course_verify_", dir=ROOT) as temp:
        temp = Path(temp)
        obs = temp / "observations.npz"
        np.savez_compressed(obs, **{k: data[k][indices] for k in ("vec", "pov", "mask")})
        output = {}
        for mode, code_root in (("old", ROOT), ("false", course), ("true", course)):
            result = temp / f"{mode}.npz"
            cmd = [sys.executable, str(Path(__file__).resolve()), "--course-root", str(course),
                   "--source", str(source), "--export", str(export), "--worker",
                   str(code_root), str(obs), str(result), mode]
            subprocess.run(cmd, check=True, cwd=code_root)
            with np.load(result) as saved:
                output[mode] = {key: saved[key] for key in saved.files}
        baseline = output["old"]
        comparisons = {}
        for mode in ("false", "true"):
            logits = output[mode]["logits"][:, :baseline["logits"].shape[1]]
            values = output[mode]["value"]
            comparisons[mode] = {
                "max_abs_logits_difference": float(np.max(np.abs(logits - baseline["logits"]))),
                "max_abs_value_difference": float(np.max(np.abs(values - baseline["value"]))),
                "same_argmax": int((logits.argmax(axis=1) == baseline["logits"].argmax(axis=1)).sum()),
                "samples": len(indices),
                "course_output_actions": int(output[mode]["logits"].shape[1]),
            }
            if (not np.allclose(logits, baseline["logits"], rtol=1e-5, atol=1e-5) or
                    not np.allclose(values, baseline["value"], rtol=1e-5, atol=1e-5)):
                raise AssertionError(f"Course forward mismatch (upgrade={mode}): {comparisons[mode]}")
    report = {"samples": len(indices), "source_sha256": digest(source), "export_sha256": digest(export),
              "course_models_py_sha256": digest(course / "mc_rl/models.py"),
              "observations": "107 evenly-spaced samples from foraging_v3 validation",
              "note": "Newer course input dimensions are zero-padded and additional actions are masked; does not verify evaluate(agent).",
              "upgrade_false": comparisons["false"], "upgrade_true": comparisons["true"]}
    output_text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="\n") as output:
            output.write(output_text)
    print(output_text)


if __name__ == "__main__":
    main()
