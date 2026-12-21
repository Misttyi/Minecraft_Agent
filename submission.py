"""V15 Final course entry. Same survive_day controller and actor as the 100-world run."""
import hashlib
import os
from pathlib import Path
import sys
import types

import torch

HERE = Path(__file__).resolve().parent
SHA256 = "25aa0165999ecf6ff3d9a54672ccfa5241ae31c0addafe9879ab95828d47e2c9"


def build():
    # On Windows only, upstream research scripts import a POSIX file lock.
    # Inference never takes this lock. Keep the shim local to model loading.
    shim = os.name == "nt" and "fcntl" not in sys.modules
    if shim:
        sys.modules["fcntl"] = types.ModuleType("fcntl")
    try:
        from mc_rl.agent3_final import SHA, load_agent
        from mc_rl.agent4_shelter import revised
        checkpoint = HERE / "weights" / "best.pt"
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != SHA256:
            raise ValueError("Expected the V15 update-297 actor")
        base = load_agent("survive_day", sample_moves=True)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["updates"] != 297 or saved["init_sha256"] != SHA:
            raise ValueError("Unexpected DAPG initialization or update")
        base.actor.load_state_dict(saved["model"], strict=True)
        policy = revised(base)
        policy.actor.eval().requires_grad_(False)
        if policy.pov_size != 64 or policy.task != "survive_day":
            raise ValueError("Unexpected V15 survival route")
        return policy
    finally:
        if shim:
            sys.modules.pop("fcntl", None)


agent = build()
