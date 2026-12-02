# Roadmap

Plans removed from the committed READMEs on 2026-12-01:

- elbows_sim: Isaac Lab and MJWarp backends (`backends/isaac.py` has the API mapping); USD scene assets;
  a dataset format consumers see. Isaac needs Linux with an RTX GPU (GCP G2/L4 or G4; not A100/H100).
- elbows_learn: VLAs, world models (`world_models/`) and neural simulators beyond PPO; the reach recipe on
  Isaac (`--backend isaac --num-envs 4096`).
- elbows_rt: Feetech write path (with the stale-target safeguards), `rt-py` Python bindings.
