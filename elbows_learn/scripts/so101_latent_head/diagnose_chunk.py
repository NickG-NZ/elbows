"""Test the existing eight-command checkpoint at different replanning intervals."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from diagnose_pickup import CACHE, HORIZON, LAGS, TEST, camera_pairs, mae
from elbows_learn.reactive.latent_head import LatentActionHead
from rollout import Policy, trial


class ChunkPolicy(Policy):
    def __init__(self, work, cfg):
        super().__init__(work, cfg)
        checkpoint = torch.load(work / "chunk.pt", map_location="cuda", weights_only=True)
        if (checkpoint["history"], checkpoint["horizon"], checkpoint["label"]) != (8, 8, "eight_ticks_chunk_90"):
            raise ValueError("Expected the dense-history eight-command checkpoint")
        state = checkpoint["state_dict"]
        self.head = LatentActionHead(*(state[k] for k in ("robot_mean", "robot_scale", "delta_scale"))).cuda().eval()
        self.head.load_state_dict(state)
        self.index = 0
        self.plan = None

    def act(self, old, newest, states, commands):
        if self.index == 0:
            history = np.concatenate((states * self.scale + self.offset, commands * self.scale + self.offset), axis=-1)
            robot = torch.as_tensor(history, device="cuda", dtype=torch.float32).flatten(1)
            offsets = self.head(torch.stack((old, newest), 1), robot).cpu().numpy()
            # All eight outputs were trained relative to the same, most recent command.
            self.plan = commands[:, -1:, :] + offsets / self.scale
            if not np.isfinite(self.plan).all():
                raise ValueError("Nonfinite chunk prediction")
        command = self.plan[:, self.index]
        self.index = (self.index + 1) % 8
        return command


def feedback_by_interval(head):
    result = {}
    lower = torch.tensor([-100.0] * 5 + [0.0], device="cuda")
    for ep in TEST:
        data = torch.load(CACHE / f"{ep}.pt", weights_only=True, map_location="cpu")
        robot = data["robot"].float().cuda()
        ticks = torch.arange(7, len(robot) - HORIZON, HORIZON)
        entry = {"windows": len(ticks)}
        for span in (1, 4, 8):
            own = robot[ticks[:, None] + LAGS, 6:].clone()
            for dt in range(HORIZON):
                if dt % span == 0:
                    t = ticks + dt
                    hist = robot[t[:, None] + LAGS].clone()
                    hist[:, :, 6:] = own
                    plan = own[:, -1:] + head(camera_pairs(data["maps"], t), hist.flatten(1))
                command = plan[:, dt % span].clamp(lower, torch.full_like(lower, 100.0))
                own = torch.cat((own[:, 1:], command[:, None]), dim=1)
            entry[span] = mae((command - robot[ticks + HORIZON, 6:]).cpu())
        result[ep] = entry
    return result


@torch.inference_mode()
def main(work):

    cfg = json.loads((work / "settings.json").read_text())
    torch.set_num_threads(2)
    policy = ChunkPolicy(work, cfg)
    (work / "out").mkdir()
    result = {
        "chunk_sha256": hashlib.sha256((work / "chunk.pt").read_bytes()).hexdigest(),
        "feedback_30_ticks_native": feedback_by_interval(policy.head),
        "eight_tick_simulation": trial(work, cfg, policy, None),
    }
    (work / "diagnosis.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
