# How robust is a learned balance policy to delay and muscle weakness?

Simulated standing balance with 80 leg muscles (MyoSuite `myoLegStandRandom-v0` [1]). 29 December 2026. Back to the [project page](../README.md).

## Summary

The system is a model-based muscle controller plus a small policy trained with PPO that adjusts the controller's goals every 50 ms. This report tests how repeatable the benefit of the policy is, and when it breaks down.

1. **The benefit is repeatable.** Without delay, three independently trained policies stand from 91.0–93.5% of 600 new poses. The controller alone manages 84.7%.
2. **The benefit survives delay and weakness, but shrinks for pushes.** From random poses, the policy helps in all nine conditions tested (+8 to +17 points). For pushes, the gain falls from 22 points in the mildest condition to 4 in the hardest.
3. **Retraining under delay did not help.** I tried two settings with three full-length seeds each. On average, neither beat the original policy, and the final checkpoints were worse.
4. **The policy does not use a new balance strategy.** It steps slightly less often than the controller alone and, in most conditions, uses slightly less hip torque.

All results are from simulation. They are not estimates of fall risk in people.

## 1. Setup

- **Controller, every 10 ms.** A bounded least-squares problem finds muscle activations that keep the centre of mass, trunk and feet near their targets. A hand-written rule triggers a step when the capture point nears the edge of the feet.
- **Policy, every 50 ms.** An 11-number command shifts those targets. A zero command gives the controller alone, which is the "controller only" baseline throughout.
- **Delay.** The controller sees the body as it was 100–200 ms ago. A predictor replays the muscle commands already sent through an internal body model to estimate the present. It does not know about pushes.
- **Imperfections.** All delay tests include sensor noise and an internal model that is 5% too heavy and 10% too weak. I chose these levels by hand.
- **Weakness.** The active force of every muscle is scaled to 80% or 60%, the same method as MyoSuite's sarcopenia condition (which uses 50%). The controller knows the new strength.
- **Tests.** "Poses" means standing for 10 s from a random start pose. "Pushes" means standing for 5 s after a 0.15 s push at the pelvis. Every policy faces the same poses and pushes within a test, and none of them were used in training.

Brackets give 95% intervals. Differences are paired and use a bootstrap over poses or push start states, so they do not include variation between training seeds.

## 2. Is the benefit repeatable?

![Three training seeds](../media/training_seeds.png)

The mean over seeds is 92.3% (SD 1.25 points), a gain of 7.6 points over the controller (5.2 to 10.2). Each seed is better on its own (paired test, p < 0.0001). No seed only helps: the three policies save 57–68 poses that the controller loses, and lose 11–22 that it holds.

## 3. Does it survive delay and weakness?

Only the released policy (seed 1) was tested here. It was never trained with delay or weakness.

![Delay and strength](../media/delay_weakness.png)

- **The policy helps in all nine conditions**, by 7.7 to 16.7 points, and every interval excludes zero.
- **Delay and weakness both hurt.** With the policy, going from 100 to 200 ms costs 9.0 points (4.3 to 14.0). Going from 100% to 60% strength costs 16.0 (11.0 to 21.0). Both together cost 31.7 (26.0 to 37.3).
- **Whether the two combine to more than their sum is unclear.** The excess is 6.7 points with the policy (0.3 to 13.0), but it is absent for the controller alone and in a smaller set of 192 pushes. I treat it as a hint only.

### Pushes

Each point below is 128 pushes: 16 directions and 8 start states.

![Push recovery](../media/delay_weakness_pushes.png)

| Delay, strength | Controller only | With policy | Gain (points) | Force recovered half the time |
|---|---|---|---|---|
| 100 ms, 100% | 53.1% | 75.3% | +22.2 (18.0 to 26.4) | 153 → 182 N |
| 100 ms, 60% | 35.3% | 47.3% | +12.0 (9.7 to 14.5) | 125 → 153 N |
| 200 ms, 100% | 17.8% | 30.0% | +12.2 (8.8 to 15.6) | 103 → 126 N |
| 200 ms, 60% | 7.0% | 11.1% | +4.1 (2.0 to 6.1) | both below 100 N |

- **The gain shrinks as conditions get harder**, by 18.1 points from the first row to the last (13.1 to 23.0). In the last row both fail most pushes, which leaves little room for a difference.
- **Backward pushes are the weak side.** In the mildest condition, the policy raises recovery from backward pushes from 26% to 60%. Forward pushes get slightly worse, from 86% to 78%.

## 4. Does retraining under delay help?

The original policy was fine-tuned with 100 ms delay, noise and model error. Training mixed random poses with pushes. The policy also received a new signal: sensed minus predicted pelvis velocity.

- **Anchored:** a strong penalty keeps the policy close to the original.
- **Loose:** a 50 times weaker penalty, twice the exploration noise and a 3 times higher learning rate.

Each run had 220 updates. "Best" is the checkpoint with the highest score in small tests during training; "last" is the end of training. All were then tested on 300 new poses.

![Retraining](../media/delay_retraining.png)

| Policy | Mean (seeds) | Difference from original |
|---|---|---|
| Original | 85.0% | – |
| Anchored, best | 84.1% (84.3, 82.3, 85.7) | −0.9 (−3.1 to +1.4) |
| Anchored, last | 81.3% (80.3, 81.7, 82.0) | −3.7 (−6.3 to −1.0) |
| Loose, best | 85.3% (same for all) | the untrained starting point |
| Loose, last | 78.2% (73.0, 82.0, 79.7) | −6.8 (−10.3 to −3.3) |

- **No loose run ever beat its starting point during training.** Its "best" checkpoint is therefore the original policy, before any update. The 0.3-point difference is a net change of one pose in 300.
- **Longer training did harm.** The last checkpoints are worse on average in both settings. Loose seeds also vary more (SD 4.7 vs. 0.9 points), and loose seed 1 ends no better than the controller alone.
- **Pushes did not change:** 65–69 of 128 recovered after retraining, against 67 for the original.
- **This replaces an earlier test** with one seed per setting, in which the loose run had stopped after 92 updates. The conclusion is the same.

A likely reason is that the predictor already removes most of the delay, so the original policy sees nearly the inputs it was trained on. I did not test this directly. The result covers two settings of one method and does not show that no training could help.

## 5. How does it stay up?

| Delay, strength | Stepped within 1 s of the push: controller → with policy | Peak change in hip flexion torque |
|---|---|---|
| 100 ms, 100% | 52% → 47% | 48.8 → 42.8 Nm |
| 100 ms, 60% | 65% → 55% | 37.3 → 35.3 Nm |
| 200 ms, 100% | 88% → 85% | 41.4 → 37.6 Nm |
| 200 ms, 60% | 93% → 90% | 35.5 → 34.9 Nm |

- **Small changes, same strategy.** Ankle and hip responses in the first 0.3 s look much like the controller's.
- **Steps seem to work better with the policy.** In the mildest condition, 49% of pushes that led to a step were recovered, against 10% for the controller. The two groups contain different pushes, so this is suggestive only.
- **Delay leads to more stepping.** For 100–150 N pushes with the policy, stepping rises from 17% at 100 ms to 75% at 200 ms (full strength). The step trigger is hand-written, so this is not learned behaviour.

## 6. Relation to human ageing

The two factors were chosen because both change with age. This is a loose analogy, not a model of an older person.

- **Delay.** Balance responses in ankle muscles start 20–30 ms later in people aged 60–75 than in those aged 20–34 [2]. The extra 50–100 ms tested here is therefore larger than normal ageing.
- **Strength.** Leg strength falls by about 3–4% per year in older adults [3], so at that rate a 20–40% loss takes roughly 5 to 17 years.
- **Stepping.** After an unexpected platform movement, older adults were twice as likely as young adults to need extra steps [4]. The simulation also steps more when delay or weakness is added, but its trigger is hand-written, so this is not evidence for the human mechanism.
- **Related simulation work.** A model of walking found that muscle changes explain most of the age-related decline [5]. Here, 40% weakness cost more than 100 ms of extra delay from random poses, but less for pushes. The ranking depends on the task and on the sizes chosen.

I read only the abstracts of references 2–5.

## 7. Limitations

- Simulation only, with a nearly exact internal model and one delay for all senses.
- Delay and weakness were tested with one policy seed.
- Anchored seed 2 completed its training and saved its final model, but the program then reported an error on exit. The cause is unknown. The saved model loads and runs normally, so it is included.
- Weakness changes force only. Older muscle is also slower, which was not modelled.
- The leg model has no trunk muscles or arms.

## 8. Reproduce

Run from the repository root. `python src/analyze_robustness.py` recomputes every number and figure here from the saved results.

| Section | Data | Command to run the test again |
|---|---|---|
| 2 | `results/seeds.json` | `python src/eval_poses.py --seed0 3000000 --policy <policy file>` |
| 3, 5 | `results/robustness.json` | `python src/eval_robustness.py --out my_robustness.json` (about 6 hours) |
| 4 | `results/retraining.json` | `python src/eval_delay.py "none,100,1,1,1" "rl,100,1,1,1" "<policy file>,100,1,1,1" --seed0 3200000` |

Training one seed takes about 1.7 hours without delay and 2.4–3 hours with it:

```bash
python src/train.py --out runs/seed2 --seed 2 --updates 320
python src/scale_policy.py runs/seed2/last.npz 0.5 runs/seed2/last_half.npz
python src/train_delay.py --out runs/anchored_s1 --seed 1 --updates 220
python src/train_delay.py --out runs/loose_s1 --seed 1 --updates 220 --anchor 0.02 --std 0.3 --lr 3e-4
```

Only the released policy (seed 1) is included in this repository.

## References

1. Caggiano V, Wang H, Durandau G, Sartori M, Kumar V. MyoSuite: a contact-rich simulation suite for musculoskeletal motor control. 2022. <https://arxiv.org/abs/2205.13600>
2. Allum JH, Carpenter MG, Honegger F, Adkin AL, Bloem BR. Age-dependent variations in the directional sensitivity of balance corrections and compensatory arm movements in man. *J Physiol*, 2002. <https://doi.org/10.1113/jphysiol.2001.015644>
3. Goodpaster BH, et al. The loss of skeletal muscle strength, mass, and quality in older adults: the Health, Aging and Body Composition Study. *J Gerontol A*, 2006. <https://doi.org/10.1093/gerona/61.10.1059>
4. McIlroy WE, Maki BE. Age-related changes in compensatory stepping in response to unpredictable perturbations. *J Gerontol A*, 1996. <https://doi.org/10.1093/gerona/51a.6.m289>
5. Song S, Geyer H. Predictive neuromechanical simulations indicate why walking performance declines with ageing. *J Physiol*, 2018. <https://doi.org/10.1113/JP275166>
