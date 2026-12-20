# SO-101 nominal motion tracking

Start from `so101_tracking_token_ppo`. See `.notes/research/system-1.md` for the four free-space
motion families, warm start and ablations. The library has 768 training motions. Every 20 ms the
actor turns ten desired joint position and velocity frames into a continuous 64-value token, then
combines it with ten steps of measured joint state and previous commands. The motor decoder has
full authority over all six normalized position commands.

Only `train.py` is editable. The baseline uses the fitted servo feedforward commands to warm start
and decreases imitation weight from 10 to zero over 120 PPO iterations. Preserve at least 120
iterations of outcome-only PPO at the end. Save the **last** actor, including the iteration counts,
under `$AR_OUT_DIR/policy.pt`. Use the token interface in `MLPPolicy`. The scorer receives no expert
labels. Keep deployment independent of the simulator, teacher, motion index and evaluation seed.

The proxy uses one L4 for 180 seconds of PPO, after the warm start. The noise profile uses four seeds.
The provisional 0.5-point keep threshold needs calibration with the noise profile before launching
lanes. Promotion checks longer training with three seeds. The short proxy can reward a model that
barely changes from imitation. Compare with the imitation-only controls in the research notes.

The score is 100 times the mean per-step outcome reward, averaged equally over the four families.
Each uses 64 distinct complete clips from a fresh motion library. The reward pays for measured tool
position (40%), orientation (30%) and jaw opening (30%). A collision, simulator failure or incomplete
clip scores zero. The separate pass rates use the original joint, tool and settling thresholds.
The visible and held-out motion libraries are generated independently.

The research question is whether PPO can improve on the warm start while keeping the ability to follow
different plans from the same state. Check for loss of accuracy well after the fade. The separate
`elbows_learn/scripts/so101_tracking/evaluate.py --paired` diagnostic tests opposite pan plans and
the original reaching task. Physical grasping and roll interception are outside this benchmark.
