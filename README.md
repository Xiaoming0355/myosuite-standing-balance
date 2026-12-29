# Standing balance with 80 muscles

A MyoSuite leg model (`myoLegStandRandom-v0`, simulated in MuJoCo) stays upright from random start poses and after pushes, driven by 80 muscles. A model-based controller computes the muscle activations; a small policy trained with PPO adjusts its goals.

![Recovering from a 300 N forward push with one step (half speed)](media/push_300N.gif)

*A 300 N forward push for 0.15 s, shown at half speed. [51-second video](media/standing_balance_1min.mp4): the same push with and without RL, delayed sensing and weaker muscles. Its 82.7% at 100 ms delay comes from a different set of 300 poses than the 85.0% in the table below.*

## Results

| Test | Result |
|---|---|
| Random start poses, stand for 10 s | **93.0%** of 600 unseen poses (95% CI 90.7–94.8) |
| Pushes, 0.15 s at the pelvis | Recovers from 150 N in all 16 directions; up to 350 N forward |
| Three training seeds, 600 further poses | 91.0–93.5%, against 84.7% for the controller alone |
| 100 ms sensory delay, sensor noise and model error | **85.0%** of 300 unseen poses, against 73.3% for the controller alone |

**This is not end-to-end RL.** The hand-designed controller alone reaches 85.2%, and the learned policy adds 7.8 points. A network that controlled the muscles directly, trained by imitating an earlier controller, reached about 40% on a separate set of 300 poses; it is not part of this repository.

![Random start poses](media/random_poses.png)

## Method

1. **Low level, every 10 ms** ([`controller.py`](src/controller.py)). A bounded least-squares problem (a small quadratic program) finds muscle activations and ground forces that keep the centre of mass, torso, posture and feet near their targets. It respects muscle limits and activation dynamics. When the capture point approaches the edge of the support polygon, the controller takes a step.
2. **High level, every 50 ms** ([`train.py`](src/train.py)). A PPO policy outputs an 11-D command: shifts of the centre-of-mass, torso and foot-placement targets, step timing, and torso weight. A zero command gives the controller on its own.
3. **Scaling.** The trained policy's output is multiplied by 0.5. At full scale it helped and hurt equally often (86.3% vs. 86.0% without RL, 300 poses). The factor was chosen on 240 development poses and then confirmed on the 600 unseen poses above, where RL saved 60 poses and lost 13.

## Push recovery

![Push recovery](media/push_recovery.png)

The policy was not trained on pushes, yet it raises recovery at 300 N from 23% to 65%. Additional training on pushes did not help.

![Push directions](media/push_directions.png)

Backward is the weakest direction: recovery is unreliable at 200 N and fails at 250 N. The centre of mass is about 8 cm from the heel edge but 12 cm from the front edge. The three trials per cell differ only in push timing, so they are not fully independent.

## Ankle, hip and stepping

![Ankle and hip torque](media/ankle_hip.png)

- **Small forward and backward pushes** are handled mainly at the ankle. The hip contributes more as the force grows.
- **Sideways pushes** are handled mainly at the hip.
- **Large pushes** (shaded) trigger a step.

People also rely mainly on the ankle for small perturbations on a normal surface [1]. Here, however, the pattern comes mostly from the hand-designed goals and body mechanics. It was not discovered by RL.

## Sensory delay

People do not sense their body instantly. In these tests the controller and policy see a delayed state. An optional predictor replays the muscle commands already sent through an internal body model to estimate the current state. It does not know about pushes.

![Delay](media/delay.png)

- **Without the predictor**, 50 ms of delay cuts success from 91.5% to 53.0%. At 100 ms the model always falls.
- **With the predictor**, standing is fully restored, but push recovery is not: a push is only noticed after the delay. The flat line is an ideal case, with no noise and an exact internal model.

A harder condition adds sensor noise and an internal model that is 5% too heavy and 10% too weak:

![Retraining](media/delay_retraining.png)

- **The original policy still helps**: 85.0% vs. 73.3% without RL (it saves 49 poses and loses 14; p < 0.0001).
- **Retraining under delay did not help.** Two settings were trained with three seeds each. On average neither beat the original policy, and the final checkpoints were worse. No loose run improved on its starting point, so its "best" checkpoint is the original policy.

![Reaction time](media/reaction_time.png)

Without noise, the first muscle responds 20 ms after the delayed signal arrives. Delays of 50–100 ms give 70–120 ms, close to the 73–110 ms reported for people [1]. That study moved the floor instead of pushing the pelvis, so the comparison is approximate.

## Delay and muscle weakness

Both reaction time and strength change with age. These tests combine a longer delay with weaker muscles. This is a loose analogy, not an estimate of fall risk in people.

![Delay and weakness](media/delay_weakness.png)

- **From random poses, the policy helps in all nine conditions**, by 8 to 17 points.
- **For pushes, its benefit shrinks as conditions get harder**: from 22 points (100 ms, full strength) to 4 points (200 ms, 60% strength).
- **It does not use a new strategy.** It steps slightly less often than the controller alone.

The [full report](docs/robustness.md) has the push limits, statistics, retraining details and comparison with ageing studies.

## Limitations

- Simulation only. Except in the delay tests, the controller reads the full simulator state and has an exact body model.
- The noise and model-error levels were chosen by hand, not fitted to human data. All senses share one delay.
- Calf use during quiet standing is not human-like: tibialis anterior is active and soleus is nearly silent, the opposite of what is measured in people [2].
- The leg model has no trunk muscles.
- Only one of the three trained policies is released, and only that one was tested with weakness.

## Run it

```bash
conda env create -f environment.yml
conda activate myo-standing
```

Run commands from the repository root. Results were produced on Windows with Python 3.11 on a CPU; other systems have not been tested.

| Task | Command |
|---|---|
| Render a push to video | `python src/render.py push.mp4 --force 300 --direction forward` |
| Random start poses | `python src/eval_poses.py` |
| Push recovery | `python src/eval_push.py` |
| Delay, noise and model error | `python src/eval_delay.py "none,100,1,1,1" "rl,100,1,1,1" --seed0 3200000` |
| Ankle/hip and reaction-time data | `python src/analyze_strategy.py` |
| Delay and muscle weakness (about 6 hours) | `python src/eval_robustness.py --out my_robustness.json` |
| Redraw the figures | `python src/make_figures.py` and `python src/analyze_robustness.py` |
| Train the policy | `python src/train.py --out runs/hl1`, then `python src/scale_policy.py runs/hl1/last.npz 0.5 runs/hl1/last_half.npz` |
| Retrain under delay | `python src/train_delay.py --out runs/anchored_s1 --updates 220` |

Evaluation runs up to 16 processes; use `--workers` to lower this if memory is short. The pose command reproduces the reported numbers, and so does the delay command as written. The push command draws different onset times from the ones in the figure, so its rates can differ by a few points (a rerun gave 29% and 69% at 300 N instead of 23% and 65%).

```
configs/   controller parameters
models/    released policy and hard start poses used in training
results/   data behind the figures
media/     figures and video
src/       code
docs/      robustness report
```

## References

1. Horak FB, Nashner LM. Central programming of postural movements: adaptation to altered support-surface configurations. *J Neurophysiol*, 1986. [PubMed](https://pubmed.ncbi.nlm.nih.gov/3734861/)
2. Di Giulio I, Maganaris CN, Baltzopoulos V, Loram ID. The proprioceptive and agonist roles of gastrocnemius, soleus and tibialis anterior muscles in maintaining human upright posture. *J Physiol*, 2009. [doi:10.1113/jphysiol.2009.168690](https://doi.org/10.1113/jphysiol.2009.168690)

Author: [Xiaoming0355](https://github.com/Xiaoming0355)

Built with [MyoSuite](https://www.myosuite.org) (Apache-2.0) and MuJoCo. The code in this repository is under the [MIT License](LICENSE).
