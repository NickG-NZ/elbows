"""Regression tests for the SO-101 dataset boundary and temporal ensemble episode boundary."""

import numpy as np
import pytest
import torch

pytest.importorskip("lerobot.policies.act.modeling_act")
from act_policy import ACTController, Processing, config_for
from act_train import Demonstrations
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE


def test_chunks_never_cross_episodes_and_mask_identifies_request(tmp_path):
    records = []
    (tmp_path / "train").mkdir()
    images = np.zeros((3, 96, 128, 3), dtype=np.uint8)
    images[:, 20, 10] = [255, 0, 0]
    images[:, 20, 75] = [0, 0, 255]
    for episode, x in enumerate((10, 75)):
        mask = np.zeros((96, 128), bool)
        mask[20, x] = True
        commands = np.broadcast_to((10 * episode + np.arange(3, dtype=np.float32))[:, None], (3, 6))
        name = f"{episode}.npz"
        np.savez(
            tmp_path / "train" / name, rgb=images, rgb_wrist=images, q=commands, command=commands, target_mask=mask
        )
        records.append({"file": name, "split": "train", "ticks": 3})
    demos = Demonstrations(tmp_path, records)
    prep = Processing(demos.stats(), "cpu")
    packed = demos.batch(np.array([1, 2, 3]), 4, prep)
    assert packed["action_is_pad"].tolist() == [
        [False, False, True, True],
        [False, True, True, True],
        [False, False, False, True],
    ]
    expected = torch.tensor([[1, 2, 2, 2], [2, 2, 2, 2], [10, 11, 12, 12]], dtype=torch.float32)
    torch.testing.assert_close(prep.decode_action(packed[ACTION])[:, :, 0], expected)
    assert packed[OBS_ENV_STATE][:, -3:].tolist() == [[1, 0, 0], [1, 0, 0], [0, 0, 1]]


def test_actor_ensembles_same_tick_in_absolute_units_and_resets(tmp_path):
    torch.manual_seed(3)
    torch.set_num_threads(1)
    cfg = config_for(3, None, device="cpu", pretrained=False)
    policy = ACTPolicy(cfg)
    stats = {
        "q_mean": torch.zeros(6),
        "q_std": torch.ones(6),
        "command_mean": torch.arange(6).float(),
        "command_std": torch.full((6,), 2.0),
    }
    ckpt = tmp_path / "policy.pt"
    torch.save({"state": policy.state_dict(), "stats": stats, "chunk_size": 3}, ckpt)
    del policy
    controller = ACTController(ckpt, 0.0)
    rgb = np.zeros((96, 128, 6), np.uint8)
    mask = np.zeros((96, 128), bool)
    mask[12:16, 24:28] = True
    q = np.zeros(6, np.float32)
    controller.begin_episode(rgb[..., :3], mask)

    def chunk():
        dual = torch.from_numpy(rgb)
        obs = controller.processing.observation(
            dual[None, ..., :3], dual[None, ..., 3:], torch.from_numpy(q)[None], controller.cue
        )
        return controller.processing.decode_action(controller.policy.predict_action_chunk(obs))[0].numpy()

    first = chunk()
    assert first.shape == (3, 6)
    np.testing.assert_allclose(controller.select_command(rgb, q), first[0], atol=2e-6)
    q[0] = 0.2
    second = chunk()
    np.testing.assert_allclose(controller.select_command(rgb, q), (first[1] + second[0]) / 2, atol=2e-6)
    controller.begin_episode(rgb[..., :3], mask)
    np.testing.assert_allclose(controller.select_command(rgb, q), second[0], atol=2e-6)
