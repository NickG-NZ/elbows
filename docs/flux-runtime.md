# FLUX 3 Action on the SO-101

The GPU server runs the pinned Black Forest Labs SO-101 checkpoint on Modal. The client on the robot host reads measured and commanded positions and both cameras from robotd. At each inference it samples eight ticks at 30 Hz. The model encodes the first and last visual snapshots. The client resizes these to 320 × 240 RGB and sends them as quality-90 JPEGs to limit upload latency. After a stop-start plan executes, the next request uses the last eight ticks observed while robotd was running that plan, with camera snapshots from the same window. The initial request and dry-runs use live history. The upstream loader applies the checkpoint's saved normalization and returns 42 absolute six-joint targets. The SO-101 configuration plays the first 16 per plan (0.53 s), then waits 0.50 s before requesting the next prediction.

## Deploy and test

Run from the repository root. The Hugging Face account used by Doppler needs access to both the [SO-101 policy](https://huggingface.co/black-forest-labs/flux-3-action-so101) and the [base encoders](https://huggingface.co/black-forest-labs/flux-3-action-base). The download runs on CPU and caches the pinned files in a Modal volume. The H100 server loads the cache offline.

```sh
doppler run -- uv run modal run elbows_learn/src/elbows_learn/deploy/flux/server.py
doppler run -- uv run modal deploy elbows_learn/src/elbows_learn/deploy/flux/server.py
export FLUX_SERVER=wss://YOUR_ENDPOINT.modal.run
doppler run -- uv run --extra g05 python -m elbows_learn.deploy.flux.client --server "$FLUX_SERVER"
```

The last command sends two synthetic requests and prints round-trip and server latency. For a recorded window, add `--observation window.npz --task 'Pick up the cube'`. The NPZ contains `state` and `command_history` as eight by six arrays and `images.scene` and `images.wrist` as eight RGB frames in uint8 HWC format. Commands are absolute targets in effect at the measured ticks. Arm joints use current LeRobot degrees about the calibrated range midpoint, and the gripper uses its calibrated 0–100 range.

## Robot client

```sh
doppler run -- uv run --extra g05 elbows-flux --setup hardware/setups/so101 \
  --server "$FLUX_SERVER" --task 'Pick up the cube'
```

This runs observation and inference only. The shared chunk node supports supervised execution after the FLUX-specific joint mapping has been verified on the rig. The node uses robotd's plan limits and records predictions through the same interface as GR00T.
