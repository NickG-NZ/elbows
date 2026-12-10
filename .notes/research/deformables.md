# Deformable materials

Cloth, rope, cables, bags and soft objects have no fixed shape. Their state is high-dimensional, partly hidden by
self-occlusion, and changes with every contact. A useful policy should handle them as well as rigid objects.

## Why it matters here

- **It tests hypothesis 1 hardest.** Deformable simulation is slower, harder to tune and further from reality than
  rigid-body simulation, so sim-to-real transfer is weakest exactly here.
- **It suits world action models.** A video model can learn how cloth moves without an explicit state or mesh.
  FastWAM's real towel-folding run fell to 10% success without the video loss
  ([wam-post-training.md](wam-post-training.md)), which suggests the video objective matters most on deformables.
- **Human video can show it.** People fold, tie and stuff things all the time (hypothesis 3).

## Candidate SO-101 tasks

One arm with a parallel gripper limits the choice. Folding a full garment needs two arms; these need one:

- Fold a small towel or cloth in half, then in quarters.
- Flatten a crumpled cloth.
- Drape a cloth over an object, or pull one off.
- Route a cable or rope into a slot or around pegs.
- Push a soft object (sponge, plush toy) into a container.

## Simulation options (to verify)

- **MuJoCo flex** (MuJoCo 3): cloth, cables and soft bodies in the backend we already use. First to try.
- **Isaac Sim / Isaac Lab:** FEM soft bodies and particle cloth in PhysX, behind the same `Sim` interface.
- **Others with deformables:** Genesis (MPM, PBD), SoftGym, DiffCloth-style differentiable simulators.

Questions for each: speed with rendering, how stable gripper contact with thin cloth is, and whether
material parameters can be randomised enough to cover real cloth.

## Data

- Community FastWAM checkpoints already include cloth folding (`nepyope/folding_fastwam` on the Hub).
- Check which large datasets in [datasets.md](datasets.md) include cloth, rope or bag tasks, and how much.
- Our own SO-101 demonstrations: a small cloth task is cheap to record if the sim side is not ready.

## Open questions

- Does post-training a WAM on deformables need the video loss on (option 2 or beyond in
  [wam-post-training.md](wam-post-training.md)) rather than a frozen video branch?
- What is the success metric: coverage, fold-line accuracy, keypoint distance to a goal shape?
- Can RL in a deformable simulator help at all, or is imitation plus real data the only practical route?
