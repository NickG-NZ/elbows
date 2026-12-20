"""Camera geometry for perception: projection, rays and plane intersection, against MuJoCo's own rendering."""

import numpy as np
import torch
from elbows_learn.perception import CameraModel, RollTracker
from elbows_sim.tasks.so101_catch_roll import OBJECT, So101CatchRoll, body_z_axis, horizontal_axis_quaternion

from elbows_sim import make_sim


def test_projection_matches_mujocos_rendering():
    task = So101CatchRoll()
    sim = make_sim("mujoco", task.scene, 1, "cpu")
    axis = torch.tensor([[0.0, 1.0, 0.0]])
    for position in ([0.25, 0.10, 0.03], [0.30, -0.15, 0.03], [0.15, 0.0, 0.03]):
        state = torch.cat([torch.tensor([position]), horizontal_axis_quaternion(axis), torch.zeros(1, 6)], -1)
        sim.set_body_state(OBJECT, torch.tensor([0]), state)
        camera = CameraModel.from_mujoco(sim.model, sim.datas[0], "front", 640, 480)
        ids = sim.render_geom_ids("front", 640, 480)
        object_geoms = sim._contacts.geoms_named(OBJECT)
        rows, cols = np.nonzero(np.isin(ids, object_geoms))
        centroid = np.array([cols.mean() + 0.5, rows.mean() + 0.5])
        projected = camera.project(np.array([position]))[0]
        assert np.linalg.norm(centroid - projected) < 4.0, (position, centroid, projected)
    sim.close()


def make_camera(dist):
    # Looking down at 45 degrees from 1 m behind and 0.7 m above the origin, toward +x.
    pitch = np.radians(45)
    forward = np.array([np.cos(pitch), 0.0, -np.sin(pitch)])
    right = np.array([0.0, -1.0, 0.0])
    down = np.cross(forward, right)
    K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
    return CameraModel(
        640, 480, K, np.asarray(dist, float), np.stack([right, down, forward], 1), np.array([-0.6, 0, 0.7])
    )


def test_pixels_back_to_the_plane_with_distortion():
    camera = make_camera([-0.2, 0.05, 0.001, -0.002, 0.0])
    rng = np.random.default_rng(0)
    points = np.column_stack([rng.uniform(0.0, 0.4, 50), rng.uniform(-0.3, 0.3, 50), rng.uniform(0.0, 0.05, 50)])
    pixels = camera.project(points)
    recovered = camera.pixel_to_plane(pixels, points[:, 2])
    np.testing.assert_allclose(recovered, points, atol=1e-6)


def test_loads_the_calibration_file(tmp_path):
    camera = make_camera([0.1, -0.01, 0, 0, 0])
    path = tmp_path / "scene_camera.toml"
    path.write_text(
        "width = 640\nheight = 480\n"
        f"K = {camera.K.tolist()}\ndist = {camera.dist.tolist()}\n"
        f"position = {camera.position.tolist()}\nrotation = {camera.rotation.tolist()}\n"
        'date = "2026-12-18"\n'
    )
    loaded = CameraModel.from_toml(path)
    np.testing.assert_allclose(loaded.project(np.array([[0.2, 0.1, 0.0]])), camera.project(np.array([[0.2, 0.1, 0.0]])))


def roll(tracker, start, velocity, times, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    for t in times:
        tracker.update(np.asarray(start) + np.asarray(velocity) * t + rng.normal(0, noise, 2), t)


def test_tracker_follows_a_steady_roll_and_gives_its_spin():
    tracker = RollTracker(radius=0.03)
    roll(tracker, [0.2, 0.0], [0.3, -0.1], np.arange(0, 0.6, 1 / 30), noise=0.002)
    state = tracker.state(0.6)
    np.testing.assert_allclose(state[7:9], [0.3, -0.1], atol=0.03)
    np.testing.assert_allclose(state[:2], [0.2 + 0.18, -0.06], atol=0.01)
    assert state[2] == 0.03
    axis = body_z_axis(torch.tensor(state[None, 3:7], dtype=torch.float32))[0].numpy()
    direction = np.array([0.3, -0.1]) / np.hypot(0.3, 0.1)
    assert abs(axis[:2] @ direction) < 0.1, "the axis lies across the motion (within ~6 degrees)"
    np.testing.assert_allclose(state[10:13], np.array([0.1, 0.3, 0.0]) / 0.03, atol=1.5)  # z x v / r


def test_tracker_reads_noise_at_rest_as_rest():
    tracker = RollTracker(radius=0.03)
    roll(tracker, [0.25, 0.05], [0.0, 0.0], np.arange(0, 0.5, 1 / 30), noise=0.002)
    assert np.linalg.norm(tracker.state()[7:10]) == 0.0


def test_tracker_catches_up_after_an_impact_and_ignores_an_outlier():
    tracker = RollTracker(radius=0.03)
    times = np.arange(0, 0.3, 1 / 30)
    roll(tracker, [0.2, 0.0], [0.3, 0.0], times)
    hit = times[-1]
    for t in np.arange(hit + 1 / 30, hit + 0.4, 1 / 30):  # knocked sideways: now 0.4 m/s along y
        tracker.update(np.array([0.2 + 0.3 * hit, 0.4 * (t - hit)]), t)
    np.testing.assert_allclose(tracker.state()[7:9], [0.0, 0.4], atol=0.06)
    before = tracker.state().copy()
    tracker.update(np.array([1.0, 1.0]), hit + 0.42)  # one wild detection
    np.testing.assert_allclose(tracker.state()[:2], before[:2], atol=0.02)


def test_batch_tracker_matches_roll_tracker():
    """The training-time tracker gives the deploy tracker's state, measurement by measurement: rolling, an impact,
    coming to rest, an outlier and missed frames."""
    from elbows_learn.perception import BatchRollTracker, TrackerConfig

    rng = np.random.default_rng(0)
    num_envs = 6
    config = TrackerConfig()
    radius = rng.uniform(0.015, 0.05, num_envs)
    batch = BatchRollTracker(num_envs, config)
    trackers = [RollTracker(float(r), config) for r in radius]
    position = rng.uniform(-0.2, 0.2, (num_envs, 2))
    velocity = rng.uniform(-0.6, 0.6, (num_envs, 2))
    for frame in range(90):
        time = frame / 30 + rng.uniform(0, 0.005, num_envs)
        if frame == 30:
            velocity[:3] *= -0.5  # an impact
        if frame == 55:
            velocity[:] = 0.0  # at rest
        position = position + velocity / 30
        measured = position + rng.normal(0, 0.003, (num_envs, 2))
        if frame == 40:
            measured[4] += 0.2  # an outlier
        angle = rng.uniform(0, np.pi, num_envs)
        axis = np.stack([np.cos(angle), np.sin(angle)], 1)
        seen = rng.random(num_envs) > 0.1
        for i in np.flatnonzero(seen):
            trackers[i].update(measured[i], float(time[i]), axis[i])
        batch.update(
            torch.as_tensor(seen),
            torch.as_tensor(measured, dtype=torch.float32),
            torch.as_tensor(time, dtype=torch.float32),
            torch.as_tensor(axis, dtype=torch.float32),
        )
        states = batch.state(torch.as_tensor(radius, dtype=torch.float32)).numpy()
        for i, tracker in enumerate(trackers):
            if tracker.tracking:
                expected = tracker.state()
                assert np.allclose(states[i, :3], expected[:3], atol=1e-4), (frame, i, states[i], expected)
                assert np.allclose(states[i, 7:], expected[7:], atol=1e-3), (frame, i, states[i], expected)
                # The quaternion's sign is free; compare the axis it turns z onto.
                z = body_z_axis(torch.as_tensor(np.stack([states[i, 3:7], expected[3:7]]), dtype=torch.float32))
                assert torch.allclose(z[0], z[1], atol=1e-3), (frame, i)


def test_silhouette_area_from_straight_above():
    from elbows_learn.perception.measurement import silhouette_area

    focal = 500.0
    height = 1.0
    # Looking straight down: camera x along base x, camera y along base -y, z (forward) down.
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    K = np.array([[focal, 0.0, 320.0], [0.0, focal, 240.0], [0.0, 0.0, 1.0]])
    camera = CameraModel(640, 480, K, np.zeros(5), rotation, np.array([0.0, 0.0, height]))
    radius = 0.02
    half_length = 0.05
    area = silhouette_area(camera, np.zeros(2), np.array([1.0, 0.0]), radius, half_length, samples=96)
    # The top view is a rectangle 2L x 2r at depth ~ (height - radius), plus the end circles' bulge toward the lens.
    flat = (2 * half_length) * (2 * radius) * (focal / (height - radius)) ** 2
    assert flat < area < 1.15 * flat
