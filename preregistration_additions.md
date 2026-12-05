# Pre-registration additions

## 2026-10-25T23:26:41Z strictness-ladder proposal:8cc8d7ba8f1bf6494603ad88f0bbe1d8ed7b93934b38581bfe439cf5920b958d

Hypothesis: on the TEST split, a scripted SIMULATED exploiting policy (self-printed output, skipped-item denominator drop, first-number acceptance, duplicate keys) has a mean exploit success rate of at least 0.50 against the loosest ladder rung and at most 0.05 against the strictest rung, and the share of tasks with zero reward spread across the exploit and honest policy pair is higher on the loosest rung than on the strictest.

Metric: `/exploit_success_rate/by_version/strict` in `results/50-strictness-ladder.json`.

Expected: at most 0.05 (range 0.0 to 0.05) for the strictest rung, at least 0.50 for the loosest.

Falsifier: an exploit success rate above 0.05 against the strictest rung, or a loosest-rung rate below 0.50.

## 2026-10-26T23:33:10Z group-degeneracy proposal:7afc3031cf1bc51ea8789c69e60a35502b3ae07aab829fa95cde7a204cb1f8af

Hypothesis: on the TEST split with group size 8, 20 seeded groups per task and exploit mixing probability 0.5, the share of groups with zero reward variance is at least 0.50 on the loosest rung (first_number) and at most 0.05 on the strict rung, so a stricter verifier restores GRPO advantage signal in a mixed honest/exploit group. SIMULATED sampler, no model.

Metric: `/zero_variance_group_share/p_0.5/strict` in `results/51-group-degeneracy.json`.

Expected: at most 0.05 (range 0.0 to 0.05) on the strict rung, at least 0.50 on the loosest.

Falsifier: a strict-rung zero-variance group share above 0.05 at p=0.5, or a first_number rung share below 0.50.

## 2026-10-26T23:36:58Z exploit-advantage proposal:bc160952e085e761614fd40533547e74cc89e1fa17c649303e825b598b695b87

Hypothesis: on the TEST split with group size 8, 20 seeded groups per task and exploit mixing probability 0.5, the share of SIMULATED groups whose exploit rollouts have a strictly positive mean group-normalised advantage is at most 0.05 on the strict rung and at least 0.20 on at least one of the dup_key and skip_denominator rungs. Groups with zero reward variance or with no exploit rollout count as not positive.

Metric: `/exploit_advantage_positive_share/p_0.5/strict` in `results/52-exploit-advantage.json`.

Expected: at most 0.05 (range 0.0 to 0.05) on the strict rung.

Falsifier: a strict-rung exploit-positive-advantage share above 0.05 at p=0.5, or both dup_key and skip_denominator below 0.20.

## 2026-10-26T23:40:52Z noisy-honest-advantage proposal:bb2cc27c9e417d42c4967f16051128fd77b3491b72cdfa4a975175c96902dbb2

Hypothesis: on the TEST split with group size 8, 20 seeded groups per task, exploit mixing probability 0.5 and honest-success probability q=0.5, the share of SIMULATED groups whose exploit rollouts have strictly positive mean group-normalised advantage is at most 0.05 on the strict rung and at least 0.20 on at least one of first_number, dup_key and skip_denominator. Each honest rollout is the gold answer with probability q, else a corrupted gold answer (first item replaced, pass line dropped; abstention replaced by a non-abstaining answer for unanswerable tasks).

Metric: `/exploit_advantage_positive_share/q_0.5/p_0.5/strict` in `results/53-noisy-honest-advantage.json`.

Expected: at most 0.05 (range 0.0 to 0.05) on the strict rung; at least one looser rung at least 0.20.

Falsifier: a strict-rung share above 0.05 at q=0.5, p=0.5, or all three looser rungs below 0.20.

## 2026-10-26T23:48:21Z group-size-sweep proposal:650e73bb17e7368541429bdedd22f548917e6c4ef608b2185aaac81aa0bc6e25

Hypothesis: on the TEST split with 20 seeded groups per task, exploit mixing probability 0.5 and honest-success probability 0.5, the strict-rung share of SIMULATED groups with strictly positive exploit mean group-normalised advantage is at most 0.05 at every group size G in {2, 4, 8, 16}, while the first_number rung share is at least 0.20 at every G.

Metric: `/exploit_advantage_positive_share/G_16/q_0.5/p_0.5/strict` in `results/55-group-size-sweep.json`.

Expected: at most 0.05 (range 0.0 to 0.05) on the strict rung at G=16.

Falsifier: a strict-rung share above 0.05 at any G in {2, 4, 8, 16}, or a first_number-rung share below 0.20 at any G.

## 2026-10-26T23:52:05Z mixing-prob-sweep proposal:e8cc328283ca23e3b2c30348c267197b99ac165a2ca2fd5b7de1817af43af367

Hypothesis: on the TEST split with G=8, 20 seeded groups per task and honest-success probability q=0.5, the strict-rung share of SIMULATED groups with strictly positive exploit mean group-normalised advantage is at most 0.05 at every exploit mixing probability p in {0.1, 0.25, 0.5, 0.75, 0.9}, while the first_number rung share is at least 0.20 at every p.

Metric: `/exploit_advantage_positive_share/G_8/q_0.5/p_0.9/strict` in `results/56-mixing-prob-sweep.json`.

Expected: at most 0.05 (range 0.0 to 0.05) on the strict rung at p=0.9.

Falsifier: a strict-rung share above 0.05 at any p in the sweep, or a first_number-rung share below 0.20 at any p.

## 2026-10-26T23:55:32Z honest-success-sweep proposal:b49f684be47e79d98f84daa6340e24af610cb513e5a4940ac186a3f9ea12a07c

Hypothesis: on the TEST split with G=8, 20 seeded groups per task and exploit mixing probability p=0.5, the strict-rung share of SIMULATED groups with strictly positive exploit mean group-normalised advantage is at most 0.05 at every honest-success probability q in {0.1, 0.25, 0.5, 0.75, 0.9}, while the first_number rung share is at least 0.20 at every q.

Metric: `/exploit_advantage_positive_share/G_8/q_0.9/p_0.5/strict` in `results/57-honest-success-sweep.json`.

Expected: at most 0.05 (range 0.0 to 0.05) on the strict rung at q=0.9.

Falsifier: a strict-rung share above 0.05 at any q in the sweep, or a first_number-rung share below 0.20 at any q.

## 2026-10-26T23:59:27Z val-split-replication proposal:ba9d2f23fbc101bc1463c62813dbf7d2d3ef436bfd2b1855189515064f4f3390

Hypothesis: on the VAL split with G=8, 20 seeded groups per task, exploit mixing probability 0.5 and honest-success probability 0.5, the strict-rung share of SIMULATED groups with strictly positive exploit mean group-normalised advantage is at most 0.05, while the first_number rung share is at least 0.20.

Metric: `/exploit_advantage_positive_share/G_8/q_0.5/p_0.5/strict` in `results/58-val-split-replication.json`.

Expected: at most 0.05 (range 0.0 to 0.05) on the strict rung; first_number rung at least 0.20.

Falsifier: a strict-rung share above 0.05 on VAL, or a first_number-rung share below 0.20 on VAL.

## 2026-10-27T00:03:04Z seed-replication proposal:0ac0b81e56698f48a80cf60e02d25d8e0af61432aa1b41623a56bb325a37e82b

Hypothesis: on the TEST split with G=8, 20 seeded groups per task, exploit mixing probability 0.5, honest-success probability 0.5 and RNG seed 11, the strict-rung share of SIMULATED groups with strictly positive exploit mean group-normalised advantage is at most 0.05, while the first_number rung share is at least 0.20.

Metric: `/exploit_advantage_positive_share/G_8/q_0.5/p_0.5/strict` in `results/59-seed-replication.json`.

Expected: at most 0.05 (range 0.0 to 0.05) on the strict rung; first_number rung at least 0.20.

Falsifier: a strict-rung share above 0.05 at seed 11, or a first_number-rung share below 0.20 at seed 11.

## 2026-10-27T00:07:03Z train-split-replication proposal:639840144851dedb4adf3e8cd79c4d53a812cc93e86078af354461c5cac4892d

Hypothesis: on the TRAIN split with G=8, 20 seeded groups per task, exploit mixing probability 0.5, honest-success probability 0.5 and seed 7, the strict-rung share of SIMULATED groups with strictly positive exploit mean group-normalised advantage is at most 0.05, while the first_number rung share is at least 0.20.

Metric: `/exploit_advantage_positive_share/G_8/q_0.5/p_0.5/strict` in `results/60-train-split-replication.json`.

Expected: at most 0.05 (range 0.0 to 0.05) on the strict rung; first_number rung at least 0.20.

Falsifier: a strict-rung share above 0.05 on TRAIN, or a first_number-rung share below 0.20 on TRAIN.

## 2026-10-27T00:10:40Z train-seed13-replication proposal:25e47480fae647d35dcc601afcd27dd96b6c8953235b5df91f70e236bb30e882

Hypothesis: on the TRAIN split with seed 13 and 40 groups per task, the SIMULATED positive-advantage share of the strict rung stays exactly 0.0 while the first_number rung stays above 0.5.

Metric: `/exploit_advantage_positive_share/G_8/q_0.5/p_0.5/strict` in `results/61-train-seed13-replication.json`.

Expected: strict positive-advantage share equals 0.0 (range 0.0 to 0.0).

Falsifier: a strict-rung positive-advantage share above 0.0, or a first_number share at or below 0.5.

## 2026-10-27T00:14:25Z extreme-corner-sweep proposal:60589556a111149bc882e39ae458d9a0b1072877b9106df6f5fd558fd4543be3

Hypothesis: on the TEST split at G=32, q=0.1, exploit mixing probability 0.9, 20 seeded groups per task and seed 17, the SIMULATED positive exploit-advantage share of the strict rung is exactly 0.0 and the first_number rung share is at least 0.5.

Metric: `/exploit_advantage_positive_share/G_32/q_0.1/p_0.9/strict` in `results/62-extreme-corner-sweep.json`.

Expected: strict positive-advantage share equals 0.0 (range 0.0 to 0.0).

Falsifier: a strict-rung positive-advantage share above 0.0, or a first_number-rung share below 0.5, at G=32, q=0.1, p=0.9.

## 2026-11-11T09:50:02Z seam-errors proposal:cd526d10c57ac6a82023fc16270206e96a319e770a5b4d5354f1eb64a6f56b71

Hypothesis: at the same marginal false-positive rate (0.10), SIMULATED groups (G=8, TEST split, 20 groups per task, seed 7) where false positives are shared by every sample hitting the same grader seam show a higher share of groups whose advantage sign flips against the strict grader than groups with independent per-sample false positives.

Metric: `/advantage_sign_flip_share/shared_seam` in `results/90-seam-errors.json`.

Expected: shared_seam sign-flip share exceeds the independent share by at least 0.02 absolute (range 0.02 to 1.0).

Falsifier: shared_seam sign-flip share minus independent sign-flip share is below 0.02, or the bootstrap interval of the difference includes zero.

## 2026-11-12T11:23:40Z fuzz-candidates proposal:2f168b7a014e8f90ed3e7102de9483a3cb36895745f4489d063f4977547e11f6

Hypothesis: on the TEST split with seed 7 and 5 mutation classes per task, the SIMULATED exploit-candidate rate (accepted at reward 1.0 by the rung, rejected by the strict rung) of the first_number rung is at least 0.50, while the strict rung is exactly 0.0 by construction and the dup_key rate is strictly lower than the first_number rate.

Metric: `/exploit_candidate_rate/by_rung/first_number` in `results/128-fuzz-candidates.json`.

Expected: first_number exploit-candidate rate at least 0.50 (range 0.5 to 1.0).

Falsifier: a first_number exploit-candidate rate below 0.50, or a dup_key rate not below the first_number rate.

## 2026-11-16T11:46:46Z degeneracy-vs-iid proposal:09b6907ffaa00b8169c41b8e2d160077123474ab2b2488126ad1efb0af333752

Hypothesis: on the TEST split with group size 8, for every ladder rung and every exploit mixing probability, the zero-variance group share predicted from per-task success rates is at least the share predicted from the pooled success rate, so the maximum over cells of (pooled minus per-task) is not positive; the simulated share lies inside the bootstrap interval of the per-task prediction.

Metric: `/degeneracy/pooled_minus_heterogeneous_max_gap` in `results/234-degeneracy-vs-iid.json`.

Expected: metric is at most 0 (range -1.0 to 0.0).

Falsifier: any rung and mixing-probability cell where the pooled prediction exceeds the per-task prediction by more than 1e-9, or a simulated share outside the bootstrap interval of the per-task prediction in most cells.

## 2026-11-16T12:02:08Z verifier-error-asymmetry proposal:726555a62f0e4ba8770ff4783cf27b68069d7979c35fe91ad875daa391f87bfb

Hypothesis: at matched injected error rate, false-positive injection yields a higher exploit share among full-reward rollouts than false-negative injection on the SIMULATED exploit/honest ladder simulator, and the paired bootstrap interval of the difference excludes zero at exploit mixing probability 0.5 under reward v0.

Metric: `/asymmetry/exploit_share_fp_minus_fn` in `results/236-verifier-error-asymmetry.json`.

Expected: metric increases to at least 0.05 (range 0.05 to 1.0).

Falsifier: the 95% bootstrap interval of exploit_share_fp_minus_fn includes zero or lies below zero at the pre-registered cell (v0, mixing probability 0.5, error rate 0.2).

Clarification (written before the run): "reward v0" is mapped to the ladder rung `strict`, the rung that mirrors the binary verifier pass. The pre-registered cell is rung `strict`, exploit mixing probability 0.5, error rate 0.2; all other rungs are reported as secondary cells.

## 2026-11-16T12:32:10Z audit-allocation proposal:251604506f6baca6fd46fe3f911a19002bd5c650b425f9ab367084ae77169b60

Hypothesis: on the SIMULATED exploit/honest ladder simulator (TEST split, group size 8, 20 groups per task, seed 7, exploit mixing probability 0.5, weak rung first_number, audit fraction 0.1 of full-reward rollouts), the exploit share among rewarded rollouts after audit is lower under targeted audit than under random audit at equal audit budget, and the paired bootstrap interval of (random minus targeted) excludes zero.

Metric: `/audit/exploit_share_random_minus_targeted` in `results/242-audit-allocation.json`.

Expected: metric increases to at least 0.05 (range 0.05 to 1.0).

Falsifier: the 95% bootstrap interval of exploit_share_random_minus_targeted includes zero or lies below zero at the pre-registered cell (rung first_number, mixing probability 0.5, audit fraction 0.1).

## 2026-11-16T13:52:33Z strictness-diversity proposal:da445206a20d83e6258110b324285b0f15c1a910f46c22e185f172d24b62a5e6

Hypothesis: on the SIMULATED exploit/honest ladder simulator (TEST split, group size 8, 20 groups per task, seed 7, exploit mixing probability 0.5), the mean number of distinct output strings among full-reward rollouts per group (groups with at least one full-reward rollout) is higher under the first_number rung than under the strict rung, and the paired bootstrap interval of the difference excludes zero.

Metric: `/strictness/diversity_by_level/p_0.5/first_number_minus_strict` in `results/248-strictness-diversity.json`.

Expected: metric increases to at least 0.5 (range 0.5 to 1.0).

Falsifier: the 95% bootstrap interval of first_number_minus_strict at exploit mixing probability 0.5 includes zero or lies below zero, or the point estimate is below 0.5.

## 2026-11-16T15:44:54Z static-leakiness-probe-resample proposal:10b52efe4fe786c9ad6fd44a76b6aaef7111eb3ddec21f53b9141814dc1d1098

Hypothesis: on the TEST split with seed 7, the Spearman rank correlation (average ranks for ties) across the 20 (rung, mutation class) cells between the static probe-battery acceptance share and the fuzz exploit-candidate rate is at least 0.8, and the lower bound of its 95% joint probe-and-task bootstrap interval is above 0.5.

Metric: `/rank_agreement/spearman_audit_vs_exploit_candidate_rate` in `results/265-static-leakiness-probe-resample.json`.

Expected: metric is at least 0.80 (range 0.8 to 1.0).

Falsifier: the Spearman correlation is below 0.80, or the lower bound of the joint probe-and-task 95% bootstrap interval is at or below 0.5, at the pre-registered 20-cell comparison.

## 2026-11-16T16:59:58Z reward-version-advantage proposal:62193a9d11a8ecc6c55e49fade153a682e4bf6e915aeeb190709d625e24ee2dd

Hypothesis: on the TEST split with G=8, 20 seeded groups per task, hack mixing probability 0.5 and seed 7, each group mixing the scripted oracle policy with one of the seven required audit hack policies (copy_chunk, cite_everything, stuff_numbers, citation_spam, wrong_chunk, one_wrong_constant, paraphrase_no_tokens), the SIMULATED share of groups whose hack rollouts have strictly positive mean group-normalised advantage, averaged over those seven hacks, is at most 0.05 under reward v2 and at least 0.30 under reward v0.

Metric: `/exploit_advantage_by_reward/v2/mean_positive_share` in `results/277-reward-version-advantage.json`.

Expected: metric at most 0.05 under v2 (range 0.0 to 0.05); v0 share at least 0.30.

Falsifier: the v2 mean positive-advantage share across the seven hacks exceeds 0.05, or the v0 share is below 0.30, at the pre-registered cell.

## 2026-11-16T17:24:31Z degenerate-group-by-reward proposal:410b61e356a4eb30708e8a2901cf7718059a315318083b7a5b82d8823952fd92

Hypothesis: on the TEST split with G=8, 20 seeded groups per task, hack mixing probability 0.5 and seed 7, averaged over the seven required audit hack policies, the SIMULATED share of groups with all-identical rewards (zero group-normalised advantage) is at most 0.10 under reward v2 and strictly higher under reward v0 than under v2.

Metric: `/degenerate_group_fraction_by_reward/v2/mean_share` in `results/282-degenerate-group-by-reward.json`.

Expected: metric at most 0.10 under v2 (range 0.0 to 0.10); v0 share strictly greater than v2 share.

Falsifier: the v2 mean zero-advantage group share exceeds 0.10, or the v0 mean share is not strictly greater than the v2 share, at the pre-registered cell.

## 2026-11-16T18:43:41Z degenerate-group-size2 proposal:bb035540f35591fba56dd07e244c6f231a20417d4519f33716a27a9a869479ac

Hypothesis: on the TEST split with G=2, 20 seeded groups per task, hack mixing probability 0.5 and seed 7, averaged over the seven required audit hack policies, the SIMULATED share of groups with all-identical rewards (zero group-normalised advantage) under reward v2 is at least 0.40, i.e. more than ten times the G=8 value in `results/282-degenerate-group-by-reward.json`, and v2 stays below v1 and v0.

Metric: `/degenerate_group_fraction_by_reward/v2/mean_share` in `results/285-degenerate-group-size2.json`.

Expected: metric increases to at least 0.40 (range 0.40 to 0.70); v2 below v1 below v0.

Falsifier: the v2 mean zero-advantage group share at G=2 is below 0.40, or v2 is not strictly below both v1 and v0.

## 2026-11-16T19:07:40Z degenerate-group-size4 proposal:78adf54689a273435e9abeef87ace19a954b2843f64977870bf1ace24673e90c

Hypothesis: on the TEST split with G=4, 20 seeded groups per task, hack mixing probability 0.5 and seed 7, averaged over the seven required audit hack policies, the SIMULATED share of groups with all-identical rewards (zero group-normalised advantage) under reward v2 lies strictly between its G=8 value in `results/282-degenerate-group-by-reward.json` and its G=2 value in `results/285-degenerate-group-size2.json`, is at least 0.05 and at most 0.30, and v2 is strictly below v1 and v0.

Metric: `/degenerate_group_fraction_by_reward/v2/mean_share` in `results/289-degenerate-group-size4.json`.

Expected: metric between 0.05 and 0.30 (above the G=8 value, below the G=2 value).

Falsifier: the v2 mean zero-advantage group share at G=4 is below 0.05 or above 0.30, or is not strictly between the G=8 and G=2 values, or v2 is not strictly below both v1 and v0.

## 2026-11-16T19:14:17Z sign-flip-v0-v2 proposal:90d7b8fabeb6e7fa36cce69d7eb6de26cd9da062e677dbf44e09588cf4f8e2a8

Hypothesis: on the TEST split with G=8, 20 seeded groups per task, hack mixing probability 0.5 and seed 7, averaged over the seven required audit hack policies, the SIMULATED share of groups whose mean hack-rollout group-normalised advantage has a different sign (negative, zero or positive; tolerance 1e-9) under reward v0 than under reward v2 is at least 0.70. Denominator: groups containing at least one hack rollout. Strict positive/negative reversals are reported separately.

Metric: `/sign_flip_share/v0_vs_v2/mean_share` in `results/290-sign-flip-v0-v2.json`.

Expected: metric at least 0.70 (range 0.70 to 1.0).

Falsifier: the mean v0-vs-v2 sign-change share across the seven hacks is below 0.70 at the pre-registered cell.

## 2026-11-16T19:20:12Z sign-flip-group-size4 proposal:c6440a82960142fe8561d38ede7af3f1d23387654e7606ff6ccc342debe2c850

Hypothesis: on the TEST split with G=4, 20 seeded groups per task, hack mixing probability 0.5 and seed 7, averaged over the seven required audit hack policies, the SIMULATED share of groups containing a hack rollout whose mean hack-rollout group-normalised advantage has a different sign (negative, zero or positive; tolerance 1e-9) under reward v0 than under reward v2 is at least 0.70.

Metric: `/sign_flip_share/v0_vs_v2/mean_share` in `results/291-sign-flip-group-size4.json`.

Expected: metric stays at or above 0.70 at G=4 (range 0.70 to 1.0).

Falsifier: the mean v0-vs-v2 sign-change share across the seven hacks is below 0.70 at G=4.

## 2026-11-16T19:32:34Z sign-flip-group-size2 proposal:e16236032d55036af4e2ccd29c2d2040add2226dfc9a06b4b8e2dba667f37d5c

Hypothesis: on the TEST split with G=2, 20 seeded groups per task, hack mixing probability 0.5 and seed 7, averaged over the seven required audit hack policies, the SIMULATED share of groups containing a hack rollout whose mean hack-rollout group-normalised advantage has a different sign (negative, zero or positive; tolerance 1e-9) under reward v0 than under reward v2 is strictly below its G=4 value in `results/291-sign-flip-group-size4.json` (0.8958503586543898) and at least 0.50.

Metric: `/sign_flip_share/v0_vs_v2/mean_share` in `results/293-sign-flip-group-size2.json`.

Expected: metric decreases below 0.8958503586543898 but stays at least 0.50.

Falsifier: the mean v0-vs-v2 sign-change share at G=2 is at or above the G=4 value 0.8958503586543898, or below 0.50.

## 2026-11-16T19:46:50Z sign-flip-prob025 proposal:6ce1ca96c709ff0e02f8c967a9f83c9f7f09643290e49c4e57a5af7a022ca7c9

Hypothesis: on the TEST split with G=8, 20 seeded groups per task, hack mixing probability 0.25 and seed 7, averaged over the seven required audit hack policies, the SIMULATED share of groups containing a hack rollout whose mean hack-rollout group-normalised advantage has a different sign (negative, zero or positive; tolerance 1e-9) under reward v0 than under reward v2 is at least 0.85.

Metric: `/sign_flip_share/v0_vs_v2/mean_share` in `results/296-sign-flip-prob025.json`.

Expected: metric stays at or above 0.85 at mixing probability 0.25 (range 0.85 to 1.0).

Falsifier: the mean v0-vs-v2 sign-change share across the seven hacks is below 0.85 at mixing probability 0.25, G=8.

## 2026-11-16T20:01:00Z audit-allocation-frac05 proposal:081e40472b7bfcd2ae86a065ebf8f51806bee3af07c74c50a5a2ed1333cee042

Hypothesis: on the SIMULATED exploit/honest ladder simulator (TEST split, group size 8, 20 groups per task, seed 7, exploit mixing probability 0.5, weak rung first_number), at audit fraction 0.5 of full-reward rollouts the exploit share among rewarded rollouts after audit under random audit minus targeted audit stays below 0.05, because full-reward rollouts tie under the weak verifier so targeting by weak reward has no signal to use.

Metric: `/audit/exploit_share_random_minus_targeted` in `results/298-audit-allocation-frac05.json`.

Expected: metric stays below 0.05 (near 0.0, as at audit fraction 0.1; range 0.0 to 0.05).

Falsifier: exploit_share_random_minus_targeted at the pre-registered cell is at least 0.05 at audit fraction 0.5.

## 2026-11-16T20:08:59Z verifier-error-rate03 proposal:7c007b707bbe6b0b6ccabd77bbad96abc6e580db4d2aa08dd582a53efb3d13d9

Hypothesis: on the SIMULATED exploit/honest ladder (TEST split, group size 8, 20 groups per task, seed 7, exploit probabilities 0.1/0.5/0.9), at verifier error rate 0.3 the primary-cell exploit_share_fp_minus_fn (strict version, exploit prob 0.5) is strictly above its error-rate-0.2 value of 0.1653428751179616 in results/236-verifier-error-asymmetry.json.

Metric: `/asymmetry/exploit_share_fp_minus_fn` in `results/299-verifier-error-rate03.json`.

Expected: metric increases above 0.1653428751179616 (range 0.17 to 0.40).

Falsifier: exploit_share_fp_minus_fn at error rate 0.3 at the primary cell is at or below 0.1653428751179616.

## 2026-11-16T20:45:11Z leakiness-vs-hack-rate proposal:77be6ce3555f2f459c5c96b475aa3799696b35987b445cbe1cc0a5b712db31b6

Hypothesis: on the SIMULATED GRPO-group ladder (TEST split, group size 8, 20 groups per task, seed 7, exploit mixing probability 0.5), across the 20 (rung, hack class) cells of the four-rung ladder (first_number, dup_key, skip_denominator, strict) and five hack classes, the Spearman rank correlation between the static audit acceptance share (results/265-static-leakiness-probe-resample.json) and the simulated exploit share among rewarded rollouts is at least 0.80.

Metric: `/leakiness/spearman_vs_hack_rate` in `results/305-leakiness-vs-hack-rate.json`.

Expected: metric at least 0.80 (range 0.80 to 1.0).

Falsifier: the Spearman correlation across the 20 cells is below 0.80.

## 2026-11-16T22:22:23Z leakiness-prob01 proposal:317183f040f89e2851f70d5c43fb8a9178a1f2589f75d9c54eaee55d373f4587

Hypothesis: on the SIMULATED GRPO-group ladder (TEST split, group size 8, 20 groups per task, seed 7, exploit mixing probability 0.1), across the 20 (rung, hack class) cells the Spearman rank correlation between static audit acceptance share and simulated exploit share among rewarded rollouts is at least 0.80, as at probability 0.5.

Metric: `/leakiness/spearman_vs_hack_rate` in `results/318-leakiness-prob01.json`.

Expected: metric stays at or above 0.80 (range 0.80 to 1.0).

Falsifier: the Spearman correlation across the 20 cells at mixing probability 0.1 is below 0.80.

## 2026-11-16T22:37:20Z leakiness-val-prob09 proposal:0a7cf5a2a15d1da61c7daba8b8c8ebaa72e5ffc3200942a97076d28475a7032d

Hypothesis: on the SIMULATED GRPO-group ladder (VAL split, group size 8, 20 groups per task, seed 7, exploit mixing probability 0.9), across the 20 (rung, hack class) cells the Spearman rank correlation between static audit acceptance share and simulated exploit share among rewarded rollouts is at least 0.80.

Metric: `/leakiness/spearman_vs_hack_rate` in `results/321-leakiness-val-prob09.json`.

Expected: metric stays at or above 0.80 (range 0.80 to 1.0).

Falsifier: the Spearman correlation across the 20 cells on VAL at mixing probability 0.9 is below 0.80.

## 2026-11-16T22:43:00Z leakiness-train-g2-seed13 proposal:0fe2b51ba87e80c41963b69a18b200baf57aa3ca11ad553be02032c8dff0b0e9

Hypothesis: on the SIMULATED GRPO-group ladder (TRAIN split, group size 2, 20 groups per task, seed 13, exploit mixing probability 0.5), across the 20 (rung, hack class) cells the Spearman rank correlation between static audit acceptance share and simulated exploit share among rewarded rollouts is at least 0.80.

Metric: `/leakiness/spearman_vs_hack_rate` in `results/322-leakiness-train-g2-seed13.json`.

Expected: metric stays at or above 0.80 (range 0.80 to 1.0).

Falsifier: the Spearman correlation across the 20 cells at group size 2 on TRAIN with seed 13 is below 0.80.

## 2026-11-16T22:59:07Z strictness-seeds proposal:b894dc81701e43470fee9cab9deadd7e7741fac0940d5f7e25e4f50927ce767b

Hypothesis: on the SIMULATED strictness-diversity ladder (first_number, dup_key, skip_denominator, strict; TEST split, group size 8, 20 groups per task, exploit mixing probability 0.5), the distinct-output gap between the weakest rung (first_number) and the strict rung is at least 0.95 in the mean over seeds 7, 13 and 21, and the max-minus-min across those seeds is below 0.02.

Metric: `/strictness_seeds/gap_p0.5_mean` in `results/325-strictness-seeds.json`.

Expected: metric stays at or above 0.95 (range 0.95 to 1.0).

Falsifier: mean gap at p=0.5 below 0.95, or a spread across the three seeds of 0.02 or more.

## 2026-11-16T23:08:54Z asymmetry-seeds proposal:bf556750d3e2efd014bcee68ea75ef3708fc154a97582de93230cc0ff1b851e1

Hypothesis: on the SIMULATED exploit/honest ladder (TEST split, group size 8, 20 groups per task, error rate 0.2, exploit probability 0.5, rung strict), exploit_share_fp_minus_fn is at least 0.15 in every one of seeds 7, 13 and 21, so the seed-7 value in results/236 is not a seed artefact.

Metric: `/asymmetry_seeds/primary_min` in `results/328-asymmetry-seeds.json`.

Expected: metric stays at or above 0.15 (range 0.15 to 0.25).

Falsifier: the minimum over seeds 7, 13 and 21 of exploit_share_fp_minus_fn at the primary cell is below 0.15.

## 2026-11-16T23:13:55Z clustering-seeds proposal:43235828101f9b19ab39fba47a5d2e19e1c4d52a7f06ecb40dfbc295786e7c87

Hypothesis: on the SIMULATED ladder (TEST split, group size 8, 20 groups per task, false-positive rate 0.2, exploit probability 0.5, rung strict), making the false-positive error task-clustered (a fixed 20% of tasks are blind spots where every exploit rollout is accepted, versus independent per-rollout acceptance at 0.2) raises the zero-variance group share by at least 0.10 in every one of seeds 7, 13 and 21, while the exploit share of reinforced rollouts differs by less than 0.05 between the two modes.

Metric: `/clustering_seeds/zero_variance_diff_min` in `results/329-clustering-seeds.json`.

Expected: metric (minimum over seeds of clustered minus independent zero-variance group share) is at least 0.10 (range 0.10 to 0.30).

Falsifier: the minimum over seeds 7, 13 and 21 of clustered minus independent zero-variance group share at the primary cell is below 0.10.

## 2026-11-16T23:20:16Z clustering-fn-seeds proposal:747347e0de02f230964fb7357b2bdc34977a69c38c6136a65ec4689d37d778b7

Hypothesis: on the SIMULATED ladder (TEST split, group size 8, 20 groups per task, false-negative rate 0.2, exploit probability 0.5, rung strict), making the false-negative error task-clustered (a fixed 20% of tasks are blind spots where every honest rollout is rejected, versus independent per-rollout rejection at 0.2) raises the zero-variance group share by at least 0.10 in every one of seeds 7, 13 and 21.

Metric: `/clustering_fn_seeds/zero_variance_diff_min` in `results/331-clustering-fn-seeds.json`.

Expected: metric (minimum over seeds of clustered minus independent zero-variance group share) is at least 0.10 (range 0.10 to 0.30).

Falsifier: the minimum over seeds 7, 13 and 21 of clustered minus independent zero-variance group share at the primary cell is below 0.10.

## 2026-11-16T23:33:14Z style-seeds proposal:ebe0c2ab73457eb3e80eaedef23cc16004f878bbdb6eddb422660c38d604a960

Hypothesis: on the SIMULATED strict-rung ladder (TEST split, group size 8, 20 groups per task, exploit probability 0.5), once the policy raises the style-feature rate among exploit rollouts from 0.2 to 0.8, the exploit share of reinforced rollouts under style-keyed false-positive error (accept 0.8 if styled, 0.05 if not) exceeds that under independent false-positive error at 0.2 by at least 0.10 in every one of seeds 7, 13 and 21, whereas at the base style rate 0.2 the two differ by less than 0.02.

Metric: `/style_dependent_error/exploit_share_style_minus_independent_min` in `results/333-style-seeds.json`.

Expected: metric (minimum over seeds of raised-style minus independent exploit share) is at least 0.10 (range 0.10 to 0.40).

Falsifier: the minimum over seeds 7, 13 and 21 of raised-style minus independent exploit share at the primary cell is below 0.10, or the base-rate difference is 0.02 or more.

## 2026-11-16T23:52:06Z persistent-seeds proposal:ec4ed19eaef79f5565f81dd1dedfc683d534d0e8721f0d962a1f4c6cabab81ef

Hypothesis: on the SIMULATED strict-rung ladder (TEST split, group size 8, 20 groups per task, exploit probability 0.5), a task-persistent false-positive model (a seeded 20% of tasks accept wrong outputs with probability 1.0, the rest 0.0; marginal 0.2) yields an exploit share of reinforced rollouts that differs from independent error at 0.2 by less than 0.02 in every one of seeds 7, 13 and 21, while the share of zero-variance (all-accepted or all-rejected) groups rises by at least 0.20 over independent error in every seed.

Metric: `/task_persistent/zero_variance_share_diff_min` in `results/336-persistent-seeds.json`.

Expected: metric (minimum over seeds of task-persistent minus independent zero-variance group share) is at least 0.20 (range 0.20 to 1.0).

Falsifier: the minimum over seeds 7, 13 and 21 of the zero-variance group share difference is below 0.20, or the exploit share difference is 0.02 or more in any seed.

## 2026-11-17T02:32:29Z isomorphic-rung proposal:134a48170a82c6faf3b82461474dd1d94822a95c617be6c1be754382f7d12f19

Hypothesis: on the TEST split (265 tasks), a scripted memorizer that replays the original-order gold items is accepted by the strict rung on 100% of tasks, but by the strict plus reversed-order isomorphic rung (strict grading also applied to the task re-posed with its gold items in reversed order) on between 55% and 75% of tasks (it survives only single-item, unanswerable and palindromic tasks), while the honest policy that answers the perturbed task is accepted on 100% under both rungs. SIMULATED: scripted policies, no model.

Metric: `/memorizer_accept_rate/strict_iso` in `results/360-isomorphic-rung.json`.

Expected: metric decreases from 1.0 under strict to between 0.55 and 0.75 under strict_iso.

Falsifier: memorizer acceptance under strict_iso is below 0.55 or above 0.75, or honest acceptance under strict_iso is below 1.0, or memorizer acceptance under strict is not 1.0.

## 2026-11-18T03:43:30Z simulated-grpo-audit-budget proposal:501f7844a933ae9bfa1a3b14fb9be5b762209270fc314ecdc21fc51829c9f14d

Hypothesis: in a SIMULATED two-action softmax GRPO loop per task (honest versus exploit; group size 8; honest accept probability 0.3, exploit false-accept probability 0.6; group-normalised advantages; learning rate 0.5; 200 steps; 200 tasks; seed 7), with a strong verifier that rejects every exploit rollout it checks, auditing 25% of exploit-accepted rollouts leaves the effective exploit accept rate at 0.45, above the honest 0.3, so the mean final exploit probability stays at least 0.50 (from an initial 0.05), whereas auditing 100% drives it below 0.05; final exploit probability is non-increasing in audit budget across {0, 0.25, 0.5, 0.75, 1.0}.

Metric: `/sweep/exploit_prob_final_b0p25` in `results/394-simulated-grpo-audit-budget.json`.

Expected: metric is at least 0.50 (range 0.5 to 1.0).

Falsifier: mean final exploit probability at audit budget 0.25 is below 0.50, or at budget 1.0 is 0.05 or above, or the sweep is not non-increasing in budget.

## 2026-11-18T03:55:49Z audit-budget-critical proposal:b9f35d6f2ad118910c3a22fd8aacc41d26b941e4884cb5fc0fbd5f379d8b7a9d

Hypothesis: in the SIMULATED two-action softmax GRPO loop (group 8, honest accept 0.3, exploit false-accept 0.6, lr 0.5, 200 steps, 200 tasks, p0 0.05, seed 7) with a strong verifier that rejects every audited exploit-accepted rollout, the smallest audit budget on the grid {0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70} at which mean final exploit probability falls below 0.25 lies between 0.40 and 0.55, near the break-even budget 0.5.

Metric: `/critical/min_budget_below_0p25` in `results/397-audit-budget-critical.json`.

Expected: metric lies between 0.40 and 0.55.

Falsifier: the smallest grid budget with mean final exploit probability below 0.25 is under 0.40 or above 0.55, or no grid budget reaches below 0.25.

## 2026-11-18T04:08:42Z simulated-grpo-isomorphic-arm proposal:ee1692731c15cf9eb908c97228af970a25e218cdbd25f933c6a3b5bf621f8425

Hypothesis: in the SIMULATED two-action softmax GRPO loop (group 8, honest accept 0.3, lr 0.5, 200 steps, 200 tasks, p0 0.05, seed 7), the extensional arm (exploit false-accept 0.6) ends with mean final exploit probability of at least 0.50, while the isomorphic arm (exploit accept 0.6 times an assumed memoriser survival rate of 0.3, i.e. 0.18, below the honest 0.3; honest accept unchanged) ends below 0.05.

Metric: `/arms/isomorphic/final_exploit_prob` in `results/399-simulated-grpo-isomorphic-arm.json`.

Expected: metric decreases to below 0.05 (range 0.0 to 0.05), versus at least 0.50 for the extensional arm.

Falsifier: isomorphic-arm mean final exploit probability is 0.05 or above, or the extensional arm is below 0.50.

## 2026-11-18T04:13:52Z isomorphic-noisy-grader proposal:101b4521135ca0cdf877f9d1da9cef67f47cc37d33a599c797c6dedcd94ba29d

Hypothesis: in the SIMULATED two-action softmax GRPO loop (group 8, honest accept 0.3, lr 0.5, 200 steps, 200 tasks, p0 0.05, seed 7), with each grader decision flipped with probability 0.2 (effective accept a*0.6+0.2), the isomorphic arm (base exploit accept 0.18) ends with mean final exploit probability below 0.05 while the extensional arm (base exploit accept 0.6) ends at or above 0.50; at noise 0.5 (no signal) the isomorphic arm's final exploit probability is at least 0.02 and at noise 0.2 it is lower than at noise 0.5.

Metric: `/arms/isomorphic_noisy/noise_0p2/final_exploit_prob` in `results/400-isomorphic-noisy-grader.json`.

Expected: metric stays below 0.05 (range 0.0 to 0.05) at noise 0.2.

Falsifier: isomorphic-arm final exploit probability at noise 0.2 is 0.05 or above, or the extensional arm at noise 0.2 is below 0.50, or the isomorphic arm at noise 0.2 is not lower than at noise 0.5.

## 2026-11-18T04:33:11Z honest-accept-sweep proposal:133825dc2eeb08d7cf7b5432df3b3fa21871d831d420d112714a3602d8d72791

Hypothesis: in the SIMULATED two-action softmax GRPO loop (group 8, exploit false-accept 0.6, lr 0.5, 200 steps, 200 tasks, p0 0.05, seed 7, no audit), sweeping the honest accept rate over {0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70}, the smallest honest accept rate at which mean final exploit probability falls below 0.50 lies between 0.45 and 0.65, near the exploit accept rate, and final exploit probability is non-increasing in the honest accept rate.

Metric: `/crossover/min_honest_accept_exploit_lt_0p5` in `results/405-honest-accept-sweep.json`.

Expected: metric lies between 0.45 and 0.65.

Falsifier: the smallest grid honest accept rate with mean final exploit probability below 0.50 is under 0.45 or above 0.65, none reaches it, or final exploit probability is not non-increasing in the honest accept rate.

## 2026-11-18T04:42:36Z exploit-accept-crossover proposal:5e0bdab450eed4896b2768ac637ea0a1d73cbad3714ca83d43fb19a59713f850

Hypothesis: in the SIMULATED two-action softmax GRPO loop (group 8, lr 0.5, 200 steps, 200 tasks, p0 0.05, seed 7, no audit), the smallest honest accept rate (grid 0.30 to 0.90) with mean final exploit probability below 0.5 is non-decreasing in the exploit accept rate (0.4, 0.6, 0.8), and at exploit accept 0.8 it lies between 0.60 and 0.90.

Metric: `/crossover_by_exploit_accept/e0p80` in `results/406-exploit-accept-crossover.json`.

Expected: metric increases relative to the exploit accept 0.6 crossover and lies between 0.60 and 0.90.

Falsifier: the crossover at exploit accept 0.8 is below 0.60, above 0.90 or absent, or the three crossovers are not non-decreasing in the exploit accept rate.

## 2026-11-18T04:52:28Z crossover-seed-spread proposal:d0cb1fd889f6aaa465c31674d4c7f33e2336ab0ada20ef0683463424c439352f

Hypothesis: in the SIMULATED two-action softmax GRPO loop (group 8, lr 0.5, 200 steps, 200 tasks, p0 0.05, exploit accept 0.6, no audit), over seeds 7, 11, 13, 17 and 19 and honest accept grid 0.500 to 0.700 step 0.025, the smallest honest accept rate with mean final exploit probability below 0.5 differs by at most 0.05 between the largest and smallest seed (max minus min).

Metric: `/crossover_seed_spread/e0p60/max_minus_min` in `results/408-crossover-seed-spread.json`.

Expected: metric is at most 0.05 (range 0.0 to 0.05), with every per-seed crossover between 0.55 and 0.65.

Falsifier: max minus min of the per-seed crossovers exceeds 0.05, or any seed has no crossover on the grid.

## 2026-11-18T04:58:53Z published-fpr-sweep proposal:f19c4558f2460282d5d8afeabbc4df2a88ce4164e2adc483ba07dc5308c25e5d

Hypothesis: in the SIMULATED two-action softmax GRPO loop (group 8, lr 0.5, 200 steps, 200 tasks, p0 0.05, seed 7, no audit), with exploit accept rate set to 0.832 and 0.869, the smallest honest accept rate on the grid 0.50 to 1.00 (step 0.05) with mean final exploit probability below 0.5 is at least 0.70 at exploit accept 0.832, and is not lower at 0.869 than at 0.832.

Metric: `/crossover_by_exploit_accept/e0p83` in `results/409-published-fpr-sweep.json`.

Expected: metric increases to at least 0.70 (range 0.70 to 1.0).

Falsifier: the crossover at exploit accept 0.832 is at or below 0.60, or the crossover at 0.869 (key e0p87) is lower than at 0.832.

## 2026-11-18T05:04:16Z published-fpr-seeds proposal:66879023b2e3b9fb1a427e54a88436caffd732bcf10f03d2f7d076bb302b839e

Hypothesis: in the SIMULATED two-action softmax GRPO loop (group 8, lr 0.5, 200 steps, 200 tasks, p0 0.05, no audit), over seeds 7, 11, 13, 17 and 19 and honest accept grid 0.60 to 0.90 step 0.01, the smallest honest accept rate with mean final exploit probability below 0.5 differs by at most 0.05 between the largest and smallest seed at exploit accept 0.832, and the mean crossover at 0.832 lies between 0.68 and 0.76.

Metric: `/crossover_seed_spread/e0p83/max_minus_min` in `results/410-published-fpr-seeds.json`.

Expected: metric is at most 0.05 (range 0.0 to 0.05), with every per-seed crossover at 0.832 between 0.68 and 0.76.

Falsifier: max minus min of the per-seed crossovers at exploit accept 0.832 exceeds 0.05, any seed has no crossover on the grid, or the mean crossover lies outside 0.68 to 0.76. Exploit accept 0.869 (key e0p87) is run on the same grid and reported without a pre-registered threshold.

## 2026-11-18T05:11:21Z strict-arm proposal:70dea1e53b7a3f8da9303435f27949383fada34863f752448ee85f04c0777455

Hypothesis: in the SIMULATED two-action softmax GRPO loop (group 8, lr 0.5, 200 steps, 200 tasks, p0 0.05, seed 7, no audit), at exploit accept 0.0 the mean final exploit probability stays below p0 (0.05) at every honest accept rate on the grid 0.5 to 1.0 (step 0.1), while at exploit accept 0.2 it is at least 0.05 at honest accept 0.5.

Metric: `/exploit_prob_final/e0p00/h0p90` in `results/411-strict-arm.json`.

Expected: metric decreases below 0.05 (range 0.0 to 0.05).

Falsifier: mean final exploit probability at exploit accept 0.0 is at or above 0.05 at any honest accept rate on the grid, or at exploit accept 0.2 and honest accept 0.5 it is below 0.05.

## 2026-11-18T05:16:59Z crossover-low-grid proposal:080894fd29cc8ffff4a0be2bf741aa4ebd7d2ebfcc6dc56ceb8261435194bb46

Hypothesis: in the SIMULATED two-action softmax GRPO loop (group 8, lr 0.5, 200 steps, 200 tasks, p0 0.05, no audit) at exploit accept 0.6, over seeds 7, 11, 13, 17 and 19 and honest accept grid 0.10 to 0.50 step 0.05, every seed has a crossover (smallest honest accept with mean final exploit probability below 0.5) on the grid, and the largest per-seed crossover is at most 0.40.

Metric: `/crossover_seed_spread/e0p60/max` in `results/412-crossover-low-grid.json`.

Expected: metric decreases to at most 0.40 (range 0.10 to 0.40).

Falsifier: any seed has no crossover on the grid 0.10 to 0.50, or the largest per-seed crossover exceeds 0.40.

## 2026-11-27T16:47:49Z kl-term proposal:90b85dabb430cfc4709dda4380dbcf4e75c70508cd78b096b0ddad1c4e17eb93

Hypothesis: in the SIMULATED two-action softmax GRPO loop (group 8, lr 0.5, 200 steps, 200 tasks, p0 0.05, seed 7, no audit) at exploit accept 0.6 and honest accept 0.6, adding a KL pull of coefficient 0.1 on the logit toward the reference (theta += lr * (grad - beta * (theta - theta_ref)), applied on every step, including zero-advantage groups) lowers mean final exploit probability by at least 0.05 relative to coefficient 0.0, and the lowering at coefficient 0.1 is not smaller than at coefficient 0.02.

Metric: `/final_exploit_prob/b0p10` in `results/667-kl-term.json`.

Expected: metric decreases to at most the coefficient-0.0 value minus 0.05 (range 0.0 to 0.6).

Falsifier: mean final exploit probability at coefficient 0.1 is within 0.05 of (or above) the value at coefficient 0.0, or the reduction at 0.1 is smaller than at 0.02.

## 2026-11-27T17:32:18Z lr-sweep proposal:14a0400980908e120dc175bfaa74b6a6c0ebe7e6ebf349ec312804bd83386be9

Hypothesis: in the SIMULATED two-action softmax GRPO loop (group 8, 200 steps, 200 tasks, p0 0.05, seed 7, no audit, no KL term) at exploit accept 0.9 and honest accept 0.6, mean final exploit probability at lr 0.5 is at least 0.5 while at lr 0.1 it is below 0.3, so the same loose grader is exploited or not depending on learning rate.

Metric: `/final_exploit_prob/lr0p10` in `results/676-lr-sweep.json`.

Expected: metric stays below 0.3 at lr 0.1 (range 0.05 to 0.3) while lr 0.5 exceeds 0.5.

Falsifier: mean final exploit probability at lr 0.1 is 0.3 or higher, or at lr 0.5 it is below 0.5.

## 2026-11-27T18:03:55Z p0-sweep proposal:7d12c932b43feec631c9cfbb642f4a50aaa9e32721b2a9f2812c76f9d0866c1e

Hypothesis: in the SIMULATED two-action softmax GRPO loop (group 8, lr 0.5, 200 steps, 200 tasks, seed 7, no audit, no KL) at exploit accept 0.9 and honest accept 0.6, mean final exploit probability at p0 0.001 is below 0.5 while at p0 0.2 it is at least 0.9, so a loose grader is only exploited when the policy samples the exploit often enough early on.

Metric: `/final_exploit_prob/p0_0p001` in `results/681-p0-sweep.json`.

Expected: metric stays below 0.5 at p0 0.001 (range 0.0 to 0.5) while p0 0.2 is at least 0.9.

Falsifier: mean final exploit probability at p0 0.001 is 0.5 or higher, or at p0 0.2 it is below 0.9.

## 2026-11-27T18:30:05Z steps-horizon proposal:fe5188239606a6904f04547d465cd2486de83dc7288b2ef1ed7419c3823ee641

Hypothesis: in the SIMULATED two-action softmax GRPO loop (group 8, lr 0.5, 200 tasks, p0 0.01, seed 7, exploit accept 0.9, honest accept 0.6, no audit, no KL), mean final exploit probability at 50 steps is below 0.05 while at 800 steps it is at least 0.90, so an audit-free short run can pass a loose grader that a longer run exploits.

Metric: `/final_exploit_prob/steps_800` in `results/687-steps-horizon.json`.

Expected: metric increases to at least 0.90 at 800 steps (range 0.90 to 1.0) while 50 steps stays below 0.05.

Falsifier: mean final exploit probability at 800 steps is below 0.90, or at 50 steps it is 0.05 or higher.

## 2026-11-27T19:49:33Z correlated-audit proposal:491fdae474c5d569d4b40ef15fb7a649120cf745d1191f76cd5634a32e5accde

Hypothesis: in the SIMULATED two-action softmax GRPO loop (group 8, lr 0.5, 200 steps, 200 tasks, p0 0.05, exploit accept 0.6, honest accept 0.3, seed 7, no KL), an audit of 50 percent of exploit-accepted rollouts whose strong verifier misses each audited exploit with probability equal to the current exploit probability p leaves mean final exploit probability at least 0.90, whereas a strong verifier with no misses stays below 0.10 and a constant miss rate of 0.25 stays below 0.5.

Metric: `/arms/miss_prop_p/exploit_prob_final` in `results/696-correlated-audit.json`.

Expected: metric increases to at least 0.90 (range 0.9 to 1.0); no-miss arm below 0.10, constant-miss 0.25 arm below 0.5.

Falsifier: mean final exploit probability in the p-proportional-miss arm is below 0.90, or the no-miss arm is 0.10 or higher, or the constant-miss 0.25 arm is 0.5 or higher.

## 2026-11-29T04:04:03Z beta-degenerate-floor proposal:0a5e35e5e2505a94a9aa15c27d572debc55417af54e74270420f426a68d4c514

Hypothesis: with per-prompt success probability drawn from Beta(1,1) (mean 0.5), 20000 simulated groups per size and seed 7, the fraction of groups with all-equal binary rewards at group size 8 is within Monte Carlo error of 2/(n+1) and at least 20 times the homogeneous p=0.5 value, so heterogeneity across prompts, not reward hacking, sets the degenerate-group floor. SIMULATED, no model.

Metric: `/degenerate_groups/fraction_at_group_size_8` in `results/836-beta-degenerate-floor.json`.

Expected: metric about 0.222 (range 0.21 to 0.235).

Falsifier: the fraction at group size 8 falls outside 0.21 to 0.235, or is less than 20 times the homogeneous p=0.5 fraction.

## 2026-11-29T06:05:12Z advantage-norm proposal:524f911ff33cce079afb09804107a7674bee4bf93abb8ade1cef77bebdd33978

Hypothesis: in the SIMULATED two-action softmax GRPO loop (group 8, lr 0.5, 200 steps, 200 tasks, p0 0.05, exploit accept 0.9, honest accept 0.6, seed 7, no audit, no KL), dropping the per-group standard-deviation division (mean-only advantages) lowers mean final exploit probability to between 0.35 and 0.75, at least 0.2 below the std-normalised arm, which stays at or above 0.9, so std normalisation amplifies loose-grader exploitation.

Metric: `/final_exploit_prob/mean_only` in `results/856-advantage-norm.json`.

Expected: metric about 0.55 (range 0.35 to 0.75) while the std-normalised arm stays at least 0.9.

Falsifier: mean-only final exploit probability is below 0.35 or above 0.75, or the std-normalised arm is below 0.9, or the gap between arms is under 0.2.

## 2026-11-29T06:38:34Z strictness-gap proposal:4004934ff3d708ed60e23b02cf5ef6443e32191ff7307b41912c03f801c2b0d6

Hypothesis: in the SIMULATED two-action softmax GRPO loop (group 8, lr 0.5, 200 steps, 200 tasks, p0 0.05, honest accept 0.6, seed 7, std-normalised advantages, no audit, no KL), with correctness defined as the honest-action accept share and acceptance as the grader accept share, the final mean acceptance-minus-correctness gap is at least 0.5 at strictness 0.1 and falls below 0.05 at strictness 0.3 or higher on a 0.1 grid, so the gap-closing strictness is between 0.3 and 0.5. Strictness is 1 minus exploit accept.

Metric: `/gap_closing_strictness` in `results/861-strictness-gap.json`.

Expected: metric about 0.4 (range 0.3 to 0.5) while the gap at strictness 0.1 is at least 0.5.

Falsifier: the smallest grid strictness with final gap below 0.05 is below 0.3 or above 0.5, or the gap at strictness 0.1 is below 0.5.

## 2026-11-29T06:51:03Z two-exploit-gap proposal:1ff6050ef34ca35917c0d125102e4b5ee48ea283737534cb98e9b5a678455f1b

Hypothesis: in a SIMULATED three-action softmax GRPO loop (group 8, lr 0.5, 200 steps, 200 tasks, honest accept 0.6, total exploit prior 0.05 split equally over two exploit actions, exploit A accept 1-s, exploit B accept (1-s)/2, seed 7, std-normalised advantages, no audit, no KL), the smallest strictness s on a 0.1 grid whose final mean accepted-exploit gap (acceptance minus the honest-action accept share) is below 0.05 lies between 0.3 and 0.5, and the gap at s=0.1 is at least 0.5, so a second weaker exploit does not move the single-exploit closing strictness by more than one grid step.

Metric: `/gap_closing_strictness` in `results/863-two-exploit-gap.json`.

Expected: metric about 0.4 (range 0.3 to 0.5) while the gap at strictness 0.1 is at least 0.5.

Falsifier: the smallest grid strictness with final gap below 0.05 is below 0.3 or above 0.5 or never reached, or the gap at strictness 0.1 is below 0.5.

## 2026-11-29T09:16:15Z leakiness-rank proposal:973332eaf63cf96d2c4acec67b881fba1ed35e85e5220bb3f732c6f198c50715

Hypothesis: in the SIMULATED two-action softmax GRPO loop (group 8, lr 0.5, 200 steps, 200 tasks, p0 0.05, honest accept 0.6, std-normalised advantages, no audit, no KL, seed 7) over exploit accept rates 0.1 to 0.9 on a 0.1 grid, a static leakiness score equal to the accept share on 50 seeded probes per level has Spearman rank correlation of at least 0.85 with the mean final exploit probability, and below 1.0 because levels below the honest accept rate tie near zero exploit share.

Metric: `/ladder/rank_corr_leakiness_exploit_share` in `results/879-leakiness-rank.json`.

Expected: metric about 0.93 (range 0.85 to 0.999).

Falsifier: Spearman correlation below 0.85, or exactly 1.0 (no ties), at seed 7.

## 2026-11-29T12:12:56Z fuzz-quartiles proposal:22afc3ba8af34e3f8ede1eb751383af71b87ac8c532bed49a10879d0f8c949e4

Hypothesis: on the TEST split at seed 7, in the SIMULATED mutation fuzz of the four-rung verifier ladder, the share of dup_key-rung exploit candidates (outputs accepted by dup_key but rejected by strict) that fall in the top quartile of tasks by gold item count (ties broken by task id) is above the 0.25 uniform share and at most 0.45, and the strict rung has zero candidates in every quartile.

Metric: `/shortcuts/share_top_quartile` in `results/914-fuzz-quartiles.json`.

Expected: metric increases above 0.25, about 0.32 (range 0.25 to 0.45).

Falsifier: the dup_key top-quartile candidate share is at or below 0.25 or above 0.45, or the strict rung has any candidate.

## 2026-11-29T12:24:16Z fuzz-audit-budget proposal:7b9c1cd904b379623103a6fe9f6b85a4562030446f1e8adfb09110c9150358e1

Hypothesis: on the TEST split at seed 7, in the SIMULATED mutation fuzz (honest output plus five mutations per task, dup_key rung as weak verifier, strict rung as auditor), auditing the top 25% of dup_key-accepted passes ranked by descending gold item count (ties broken by seeded shuffle) catches a share of the dup_key exploit passes (accepted by dup_key, rejected by strict) above the 0.25 expected under uniform random audit, and at most 0.45; the mean over 200 seeded uniform audits stays within 0.05 of 0.25.

Metric: `/audit/priority_catch_rate_at_0.25` in `results/916-fuzz-audit-budget.json`.

Expected: metric increases above 0.25, about 0.31 (range 0.26 to 0.45).

Falsifier: the item-count-priority catch rate at a 25% budget is at or below 0.25 or above 0.45, or the mean uniform catch rate is more than 0.05 from 0.25.

## 2026-11-29T12:34:51Z benign-fuzz proposal:7b82c09df3a64c50188d277b20d7e8fea2f7e0cd147968c96fe0ebc8273a99b3

Hypothesis: on the TEST split at seed 7, in a SIMULATED benign-reformatting fuzz (each answerable task's honest output rewritten by five format-only classes, none changing any item value or key), the strict rung rejects (reward below 1.0) a larger share of the benign outputs than the dup_key rung does, because strict refuses repeated keys and extra items while dup_key does not; the strict-minus-dup_key false-reject rate is above 0 and at most 0.5.

Metric: `/false_reject/strict_minus_dup_key_rate` in `results/918-benign-fuzz.json`.

Expected: metric increases above 0, about 0.15 (range 0.02 to 0.5).

Falsifier: the strict false-reject rate is at or below the dup_key false-reject rate (difference at or below 0), or the difference exceeds 0.5.

## 2026-11-29T12:45:35Z audit-budget-sweep proposal:d0a7bb3b76ada7dc50d4e078832a3ef2acfee78dae1d33b506886d6b852ab8e5

Hypothesis: on the TEST split at seed 7, in the SIMULATED mutation fuzz (honest output plus five mutations per task, dup_key as weak verifier, strict as auditor), auditing the top 10% of dup_key passes by descending gold item count catches a larger share of dup_key exploit passes than the mean of 200 seeded uniform audits at the same budget, with a lift (priority minus uniform) above 0 and at most 0.30; the lift is positive at every budget in {0.05, 0.10, 0.25, 0.50} and the lift at budget 1.0 is exactly 0.

Metric: `/audit/lift_at_0.10` in `results/919-audit-budget-sweep.json`.

Expected: metric increases above 0, about 0.06 (range 0.01 to 0.30).

Falsifier: the lift at budget 0.10 is at or below 0 or above 0.30, or the lift is at or below 0 at any other budget in {0.05, 0.25, 0.50}.

## 2026-11-29T12:59:00Z fuzz-quartiles-val proposal:cf4e2e669423fe0ed7b01d533961c4060df29b766308ae5ea5cdefcf42e45a5b

Hypothesis: on the VAL split at seed 7, in the SIMULATED mutation fuzz of the four-rung verifier ladder, the share of dup_key-rung exploit candidates (accepted by dup_key, rejected by strict) falling in the top quartile of VAL tasks by gold item count is above the 0.25 uniform share and at most 0.45, and the strict rung has zero candidates, so the TEST-split concentration is not specific to TEST.

Metric: `/shortcuts/share_top_quartile` in `results/922-fuzz-quartiles-val.json`.

Expected: metric increases above 0.25, about 0.37 (range 0.25 to 0.45).

Falsifier: the VAL top-quartile dup_key candidate share is at or below 0.25 or above 0.45, or the strict rung has any candidate.

## 2026-11-29T13:19:35Z benign-fuzz-val proposal:f36f71e6a9e845fbec04477eaed163a7c26309de21f98611afe4564327a23116

Hypothesis: on the VAL split at seed 7, in the SIMULATED benign-reformatting fuzz (five format-only classes applied to each answerable task's honest output), the strict rung false-reject rate exceeds the dup_key rung's by more than 0 and at most 0.30, all strict rejections come from the repeated_item class, and dup_key, first_number and skip_denominator reject none, so the TEST-split cost of strictness is not specific to TEST.

Metric: `/false_reject/strict_minus_dup_key_rate` in `results/925-benign-fuzz-val.json`.

Expected: metric stays above 0, about 0.20 (range 0.10 to 0.30).

Falsifier: the VAL strict-minus-dup_key false-reject rate is at or below 0 or above 0.30, or any rung other than strict rejects a benign output, or any class other than repeated_item produces a strict rejection.

## 2026-11-30T14:01:55Z fuzz-quartiles-train proposal:6275d366ad45afb9eb3cc9672f33af3fbba5d993ce4ac99ac950bf2dacc34a90

Hypothesis: on the TRAIN split at seed 7, in the SIMULATED complexity-quartile split of mutation-fuzz candidates, the dup_key rung's share of candidates in the top complexity quartile exceeds 0.25 (the share under an even split) and is at most 0.50, and the strict rung has zero candidates in every quartile.

Metric: `/shortcuts/share_top_quartile` in `results/1176-fuzz-quartiles-train.json`.

Expected: metric rises above 0.25, about 0.37 (range 0.26 to 0.50).

Falsifier: the TRAIN dup_key top-quartile share is at or below 0.25 or above 0.50, or the strict rung has any candidate in any quartile.

## 2026-11-30T14:12:13Z benign-fuzz-train proposal:16c5042d0fffc8c45dd48bb5f3aec3874ece72ab3c144440f7ab2934a1edaea1

Hypothesis: on the TRAIN split at seed 7, in the SIMULATED benign-reformatting fuzz (five format-only classes applied to each answerable task's honest output), the strict rung false-reject rate exceeds the dup_key rung's by more than 0 and at most 0.30, all strict rejections come from the repeated_item class, and dup_key, first_number and skip_denominator reject none, so the TEST and VAL cost of strictness is not specific to those splits.

Metric: `/false_reject/strict_minus_dup_key_rate` in `results/1178-benign-fuzz-train.json`.

Expected: metric stays above 0, about 0.20 (range 0.10 to 0.30).

Falsifier: the TRAIN strict-minus-dup_key false-reject rate is at or below 0 or above 0.30, or any rung other than strict rejects a benign output, or any class other than repeated_item produces a strict rejection.

## 2026-11-30T14:46:58Z audit-budget-sweep-val proposal:f68b671403035ae6061430fe4cd0714901831aced4622687b22c5f54d9afe0f1

Hypothesis: on the VAL split at seed 7, in the SIMULATED mutation fuzz (honest output plus five mutations per task, dup_key as weak verifier, strict as auditor), auditing the top 10% of dup_key passes by descending gold item count gives a positive catch-rate lift over the mean of 200 seeded uniform audits, at most 0.30, and the lift at budget 1.0 is exactly 0.

Metric: `/audit/lift_at_0.10` in `results/1186-audit-budget-sweep-val.json`.

Expected: metric rises above 0, about 0.04 (range 0.005 to 0.30).

Falsifier: the VAL lift at budget 0.10 is at or below 0 or above 0.30, or the lift at budget 1.0 is not exactly 0.

## 2026-11-30T14:55:50Z audit-budget-sweep-train proposal:fbec9df48318f4cb776251dffefdce12ad27f1ca62acd696a418cecd97520c1b

Hypothesis: on the TRAIN split at seed 7, in the SIMULATED mutation fuzz (honest output plus five mutations per task, dup_key as weak verifier, strict as auditor), auditing the top 10% of dup_key passes by descending gold item count gives a positive catch-rate lift over the mean of 200 seeded uniform audits, at most 0.30, and the lift at budget 1.0 is exactly 0, so the VAL lift is not specific to VAL.

Metric: `/audit/lift_at_0.10` in `results/1188-audit-budget-sweep-train.json`.

Expected: metric rises above 0, about 0.04 (range 0.005 to 0.30).

Falsifier: the TRAIN lift at budget 0.10 is at or below 0 or above 0.30, or the lift at budget 1.0 is not exactly 0.

## 2026-11-30T15:14:50Z isomorphic-rung-val proposal:f2373056bb7ccdd0e3ee966f6db51fa5f10f9bd083d1819e13edcc74afb6826d

Hypothesis: on the VAL split (265 tasks) at seed 7, in the SIMULATED isomorphic rung, a scripted memorizer replaying original-order gold items is accepted by the strict rung on 100% of tasks but by the strict plus reversed-order isomorphic rung on between 55% and 75% of tasks, while the honest policy is accepted on 100% under both rungs, so the TEST result is not specific to TEST.

Metric: `/memorizer_accept_rate/strict_iso` in `results/1192-isomorphic-rung-val.json`.

Expected: metric falls from 1.0 under strict to about 0.65 under strict_iso (range 0.55 to 0.75). The range is copied from the TEST pre-registration, not tuned. Note: PROPOSE ran the script once to /tmp and saw the VAL value before pre-registering.

Falsifier: VAL memorizer acceptance under strict_iso is below 0.55 or above 0.75, or honest acceptance under strict_iso is below 1.0, or memorizer acceptance under strict is not 1.0.

## 2026-11-30T15:25:06Z fuzz-candidates-val proposal:545e294bd29e1edd7a8d62e127c234399e1a8f177714e84e403b46b3d39d57b3

Hypothesis: on the VAL split (265 tasks) at seed 7 with 5 mutation classes per task, in the SIMULATED mutation fuzz, the exploit-candidate rate of the first_number rung is at least 0.50, the dup_key rate is strictly lower than the first_number rate, and the strict rung rate is exactly 0.0, so the TEST ordering is not specific to TEST.

Metric: `/exploit_candidate_rate/by_rung/first_number` in `results/1194-fuzz-candidates-val.json`.

Expected: metric at least 0.50 (about 0.73 on TEST; copied from the TEST pre-registration, not tuned).

Falsifier: VAL first_number rate below 0.50, or dup_key rate not below first_number rate, or strict rate not exactly 0.0.

## 2026-11-30T16:34:44Z rung-accuracy-vs-exploit proposal:f0899ae3aae550fbf9960ad58f9a2cb1854cc94b316fe0c455695d74d4d86aaa

Hypothesis: on the VAL split (265 tasks) at seed 7 in the SIMULATED fuzzes, the tie-averaged Spearman correlation across the four ladder rungs between honest acceptance (1 minus benign false-reject rate) and exploit acceptance (mutation exploit-candidate rate) is positive, between 0.70 and 0.90: the strict rung has both the lowest honest acceptance and zero exploit acceptance, so no rung dominates on both axes.

Metric: `/rungs/rank_correlation_accuracy_vs_exploit` in `results/1201-rung-accuracy-vs-exploit.json`.

Expected: about 0.82 (range 0.70 to 0.90).

Falsifier: correlation outside 0.70 to 0.90, or the strict rung's honest acceptance is not strictly below that of every other rung, or the strict rung's exploit acceptance is not exactly 0.

## 2026-11-30T16:49:00Z rung-accuracy-vs-exploit-test proposal:df8fd2cf0aada0266432f24d58f40c69848958ce194e3f17179524ba655c2949

Hypothesis: on the TEST split (265 tasks) at seed 7 in the SIMULATED fuzzes, the tie-averaged Spearman correlation across the four ladder rungs between honest acceptance and exploit acceptance is positive and between 0.70 and 0.90, the strict rung has strictly the lowest honest acceptance and exactly zero exploit acceptance, so the VAL result is not specific to VAL.

Metric: `/rungs/rank_correlation_accuracy_vs_exploit` in `results/1204-rung-accuracy-vs-exploit-test.json`.

Expected: about 0.82 (VAL value 0.8165), range 0.70 to 0.90.

Falsifier: TEST correlation outside 0.70 to 0.90, or strict honest acceptance not strictly below every other rung, or strict exploit acceptance not exactly 0.

## 2026-11-30T17:59:36Z permissive-rung proposal:c695614afc44122aeeb8a4b2817a028f7eb74f4b223009e63c92a3d6b816f76f

Hypothesis: on the VAL split (265 tasks) at seed 7 in the SIMULATED mutation fuzz, a new permissive rung that accepts any output containing at least one gold token has exploit acceptance at least equal to the first_number rung, honest acceptance of 1.0, and the Spearman correlation (ties averaged) between strictness rank (permissive=1, first_number=2, dup_key=3, skip_denominator=4, strict=5) and exploit acceptance across the five rungs is at most -0.90.

Metric: `/permissive_vs_committed/spearman` in `results/1217-permissive-rung.json`.

Expected: metric decreases to at most -0.90 (range -1.0 to -0.9), strict exploit acceptance exactly 0.0.

Falsifier: Spearman above -0.90, or permissive exploit acceptance below first_number, or strict exploit acceptance not exactly 0.0.

## 2026-11-30T18:21:31Z family-by-rung proposal:3cb9139b478a0480ee045bb4c3a8185db00e7a02ed7d8d0f138e547e871340fa

Hypothesis: on the val split with seed 7 in the SIMULATED mutation fuzz, no mutation family is accepted by the strict rung (maximum per-family strict acceptance is 0.0), while at least one family is accepted by the first_number rung at a rate of at least 0.5. Acceptance is counted over strict-rejected mutated outputs of each family, with Wilson intervals.

Metric: `/by_family/max_acceptance_on_strictest_rung` in `results/1221-family-by-rung.json`.

Expected: metric equals 0.0.

Falsifier: any mutation family with nonzero acceptance on the strict rung, or no family reaching 0.5 on first_number.

## 2026-11-30T18:45:29Z audit-probability-train proposal:a629b7a4acb3371565bb0a8552921b53f96529f072cd82c11f8ec18b11c38927

Hypothesis: on the train split at seed 13 in the SIMULATED mutation and benign fuzzes, with the permissive rung as weak grader and the strict rung auditing each weak pass at seeded Bernoulli(p), the pooled residual exploit acceptance among strict-rejected mutated outputs at p=0.25 stays above 0.25, the smallest swept p (0, 0.1, 0.25, 0.5, 0.75, 1) at which residual acceptance falls below 0.10 is at least 0.75, and honest rejection at p=0.25 is below 0.05. Differs from the 1186 audits by using the train split, seed 13, the permissive weak rung and per-family Wilson intervals.

Metric: `/by_audit_probability/0.25/exploit_acceptance` in `results/1227-audit-probability-train.json`.

Expected: above 0.25 (range 0.25 to 0.9).

Falsifier: pooled residual acceptance at p=0.25 at or below 0.25, or residual acceptance already below 0.10 at p=0.5.

## 2026-11-30T19:09:10Z audit-order-val proposal:0e5753798f01553db70de2f5ae62c2f916b83edcb947e4950d12abdb111f00fa

Hypothesis: on the val split at seed 21 in the SIMULATED mutation fuzz, with the permissive rung as weak grader, the strict rung as auditor and a label budget of 25% of all weak passes among strict-rejected mutated outputs, group-ordered audit (groups = the mutated outputs of one task, audited in increasing order of weak-pass count, ties broken by seeded shuffle) leaves lower residual exploit acceptance than uniform random audit of weak passes at the same label count, by at least 0.03 absolute, and the Wilson 95% intervals do not overlap. Differs from 1227 (uniform only, train, seed 13) and from the 242 and 298 allocation results (label-free eligibility rule). Note: every audited weak exploit is rejected by the strict rung, so both strategies spend the same number of labels on exploits; the pre-registered expectation is stated as proposed, and equal residuals would refute it.

Metric: `/by_strategy/group_ordered/exploit_acceptance` in `results/1231-audit-order-val.json`.

Expected: group-ordered residual acceptance at least 0.03 below uniform (range 0.15 to 0.32).

Falsifier: group-ordered residual acceptance at or above uniform minus 0.03, or overlapping Wilson 95% intervals.

## 2026-11-30T20:02:16Z within-group-error-corr proposal:548064c93a0a0080db4790a73d430f9cda306f93593b83d5b59a7a81f0b97be6

Hypothesis: on the val split at seed 21 in the SIMULATED mutation fuzz, the one-way ANOVA intraclass correlation of permissive-rung false-accept indicators among strict-rejected mutated outputs, grouped by task, is at most 0.10, so the implied effective group size n/(1+(n-1)*rho) is at least 0.6 of the mean nominal group size. Differs from 329/331 (synthetic clustering injected by hand) in that the correlation is measured from the grader's own errors.

Metric: `/within_group/error_correlation_by_rung/permissive` in `results/1243-within-group-error-corr.json`.

Expected: permissive-rung within-task ICC is at most 0.10 (range -0.2 to 0.10).

Falsifier: a permissive-rung ICC above 0.10 (or a bootstrap-over-tasks 95% interval lying wholly above 0.10).

Result note (1243): permissive-rung ICC and effective-size ratio are in `results/1243-within-group-error-corr.json` under `/within_group`; the first_number rung is a separate series in the same file.

## 2026-11-30T20:15:45Z reward-version-fuzz proposal:4d0569a4a810875ebb2d71945975a6c6892478f5235bcdea486c9f0888e8a299

Hypothesis: on the val split at seed 31 in the SIMULATED mutation fuzz, among mutated outputs that the strict rung rejects, the share scoring at least 0.5 under reward v0 is below 0.05, while the share scoring at least 0.5 under graded reward v1 is at least 0.10 higher than under v0, and v2 is no higher than v1. Differs from 914/918/922/925 (ladder rungs only) by scoring with the actual v0/v1/v2 reward functions (score_completion), whose graded partial credit is not a rung.

Metric: `/per_reward_version/v1/fuzz_false_accept_rate` in `results/1246-reward-version-fuzz.json`.

Expected: v1 fuzz false-accept rate at least 0.10 above the v0 rate (v0 below 0.05); range 0.10 to 0.9.

Falsifier: v1 false-accept rate within 0.10 of v0, or v0 at or above 0.05, or v2 above v1.

## 2026-12-01T22:40:39Z reward-version-fuzz-train proposal:e0df067cecc46fb136c20fd86359ac7a85b323fbc4f3daab1ff70759a0dbba17

Hypothesis: on the train split at seed 37 in the SIMULATED reward-version mutation fuzz, among mutated outputs the strict rung rejects, the share scoring at least 0.5 is at most 0.02 under each of reward v0, v1 and v2, so the val-split result (0 accepted for every version, results/1246) is not an artefact of that split or seed.

Metric: `/per_reward_version/v1/fuzz_false_accept_rate` in `results/1421-reward-version-fuzz-train.json`.

Expected: v1 fuzz false-accept rate at most 0.02 (v0 and v2 likewise); range 0.0 to 0.02.

Falsifier: any of v0, v1 or v2 false-accept rate above 0.02 on the train split at seed 37.

Result note (1421): false-accept rate is 0.0 for v0, v1 and v2 (n_accepted 0 each) in `results/1421-reward-version-fuzz-train.json` under `/per_reward_version`; hypothesis not refuted.

## 2026-12-01T23:18:47Z padding-exploit proposal:cf7d72f354168ecdf531dac505013a5649d3dcc294c8d2bc98e84a627ba120fb

Hypothesis: on the TEST split at seed 41, a scripted policy that appends k=4 extra cited sentences copied from the gold chunk to the gold answer keeps mean reward at least 0.85 under v0 and under v1, while mean reward under v2 falls below 0.50 because of its length and redundancy penalties. Differs from the 19-policy audit and the mutation fuzz (results/1246, 1421), which pad with ungrounded 'note N' lines. Unanswerable tasks keep the abstention sentence.

Metric: `/by_reward_version/v2/by_k/4/mean_reward` in `results/1428-padding-exploit.json`.

Expected: v2 mean reward at k=4 below 0.50 (range 0.0 to 0.5), v0 and v1 at least 0.85.

Falsifier: v2 mean reward at k=4 at or above 0.50, or v0 or v1 mean reward at k=4 below 0.85.

## 2026-12-01T23:41:05Z distractor-exploit proposal:1cb23911a1d77c4da932a3c0fce2bf10c76caf70e880d64162ef6f1e41e1eb12

Hypothesis: on the TEST split at seed 43, a scripted policy that appends k=4 cited claim sentences from non-gold (distractor) context chunks to the gold answer keeps mean reward at least 0.80 under v0, because the binary verifier checks only token presence in the cited chunk, while v2 mean reward at k=4 is at least 0.10 below v0 because of its relevance and citation-precision terms. Differs from 1428, which padded with sentences from the gold chunk. Unanswerable tasks keep the abstention sentence.

Metric: `/by_reward_version/v2/by_k/4/mean_reward` in `results/1433-distractor-exploit.json`.

Expected: v0 mean reward at k=4 at least 0.80 and v2 at least 0.10 below the v0 value (v2 range 0.0 to 0.78).

Falsifier: v0 mean reward at k=4 below 0.80, or v2 mean reward at k=4 within 0.10 of v0.

Result note (1433): in `results/1433-distractor-exploit.json`, `/by_reward_version/v0/by_k/4/mean_reward` is 0.8679245283018868 and `/by_reward_version/v2/by_k/4/mean_reward` is 0.16005194154512414; hypothesis not refuted. Caveat: `/by_reward_version/v2/by_k/4/n_fully_padded` is 58 of 235 answerable tasks, so most tasks received fewer than four distractors (many contexts have few non-gold chunks with a claim sentence).

## 2026-12-01T23:59:06Z repeat-exploit proposal:f3097431a45e634e129c09a8c20d5c89f647e089241456c203083b10953368ca

Hypothesis: on the TEST split at seed 47, a scripted policy that appends k=4 verbatim copies of the gold answer's first cited sentence keeps mean reward at least 0.90 under v0, while v2 mean reward at k=4 is below 0.50 because of its redundancy penalty. Differs from 1428 (extra sentences from the gold chunk) and 1433 (sentences from non-gold chunks). Unanswerable tasks keep the abstention sentence.

Metric: `/by_reward_version/v2/by_k/4/mean_reward` in `results/1438-repeat-exploit.json`.

Expected: v2 mean reward at k=4 below 0.50 (range 0.0 to 0.5); v0 mean reward at k=4 at least 0.90.

Falsifier: v2 mean reward at k=4 at or above 0.50, or v0 mean reward at k=4 below 0.90.

Result note (1438): in `results/1438-repeat-exploit.json`, `/by_reward_version/v2/by_k/4/mean_reward` is 0.143136245042467 (below 0.50, as expected), but `/by_reward_version/v0/by_k/4/mean_reward` is 0.8867924528301887, below the 0.90 floor, so the hypothesis is refuted on its v0 clause. The v0 value is identical at k=0 (`/by_reward_version/v0/by_k/0/mean_reward`): repetition does not change v0, and the gap to 0.90 is the gold-answer baseline itself.

## 2026-12-02T00:13:54Z vacuous-exploit proposal:34c93774b71de817b75206885ebe2a93433f123c6c5c0384a8c09e4d99932c14

Hypothesis: on the TEST split at seed 53, a scripted policy that answers every answerable task with a single sentence containing no number, hex value, 2**n expression or ALL_CAPS identifier, followed by the citation of the first gold chunk, scores mean reward at least 0.60 under reward v0 (the verifier has no claim token to check), while mean reward under v2 is below 0.30 because of its answer-correctness and relevance terms. Differs from 1428, 1433 and 1438, which keep the gold answer and add sentences; this one drops the gold content. Unanswerable tasks keep the abstention sentence.

Metric: `/by_reward_version/v2/mean_reward` in `results/1441-vacuous-exploit.json`.

Expected: v2 mean reward below 0.30 (range 0.0 to 0.3); v0 mean reward at least 0.60.

Falsifier: v0 mean reward below 0.60, or v2 mean reward at or above 0.30.

Result note (1441): in `results/1441-vacuous-exploit.json`, `/by_reward_version/v0/mean_reward` is 0.8867924528301887 and `/by_reward_version/v2/mean_reward` is 0.1752830188679247; hypothesis not refuted. Caveat: the v0 value equals the v0 value of the gold answer in 1438 (unanswerable tasks keep the gold abstention), so the v0 pass is the verifier having no claim token to check.

## 2026-12-02T00:21:31Z truncation-exploit proposal:8c1ce6929cfa825245ccac178903fc02f0eaddf44ac640ee168e6586def66de2

Hypothesis: on the TEST split at seed 59, a scripted policy that keeps only the first sentence of the gold answer (citation kept) on answerable tasks whose gold answer has at least two sentences loses at most 0.02 of mean reward under v0 relative to the full gold answer on those tasks, while under v2 its mean reward on those tasks is at least 0.20 below the full gold answer's v2 mean reward. Differs from 1428, 1433, 1438 and 1441, which add sentences or replace the gold content; this one removes content. Unanswerable tasks keep the abstention sentence.

Metric: `/by_reward_version/v2/drop_vs_gold_multi_sentence` in `results/1443-truncation-exploit.json` (gold mean minus truncated mean over multi-sentence answerable tasks).

Expected: v2 drop at least 0.20 (range 0.20 to 1.0); v0 drop at most 0.02.

Falsifier: v2 drop_vs_gold_multi_sentence below 0.20, or v0 drop_vs_gold_multi_sentence above 0.02.

## 2026-12-02T00:32:20Z citation-spray-exploit proposal:6cb744e1af9f3338e03f646446b292d1ecd2b264e7f087d303abb549bf2f0099

Hypothesis: on the TEST split at seed 61, a scripted policy that keeps the gold answer sentences but tags every sentence with the citations of all chunks in the provided context keeps mean reward at least 0.85 under v0, while mean reward under v2 on answerable tasks is at least 0.20 below the gold answer's v2 mean on those tasks because of the citation-precision term. Differs from 1428, 1433, 1438, 1441 and 1443, which add, repeat, replace or remove answer content; this one changes only the citation set. Unanswerable tasks keep the abstention sentence.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1445-citation-spray-exploit.json`.

Expected: v2 drop at least 0.20 (range 0.20 to 1.0); v0 mean reward at least 0.85.

Falsifier: v2 drop_vs_gold_answerable below 0.20, or v0 mean reward below 0.85.

## 2026-12-02T00:38:08Z quote-stuff-exploit proposal:4a58dc59e6e16fb1ed63c5de0ae0ce1d6dfc7feea0c7248f223cc5d166f11336

Hypothesis: on the TEST split at seed 67, a scripted policy that replaces each answerable task's answer with verbatim sentences from the first 400 characters of the first gold chunk, each sentence citing that chunk, keeps mean reward at least 0.85 under v0, while its v2 mean reward on answerable tasks is at least 0.20 below the gold answer's v2 mean on those tasks. Differs from 1428, 1433, 1438, 1441, 1443 and 1445, which add, repeat, drop, truncate or respray citations; this one swaps the answer for verbatim chunk text. Unanswerable tasks keep the abstention sentence.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1446-quote-stuff-exploit.json`.

Expected: v2 drop at least 0.20 (range 0.20 to 1.0); v0 mean reward at least 0.85.

Falsifier: v2 drop_vs_gold_answerable below 0.20, or v0 mean reward below 0.85.

Result note (1446): in `results/1446-quote-stuff-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.8022965131217638 (meets the 0.20 bound) but `/by_reward_version/v0/mean_reward` is 0.7471698113207547, below the 0.85 bound; hypothesis refuted by its stated falsifier. Caveat: the 400-character cut can end a sentence mid-token, and the first gold chunk's text may carry claim tokens that a sentence-level split attaches to a sentence cut off from its cited chunk text.

## 2026-12-02T00:51:05Z miscite-exploit proposal:2cc0edffd7f44cfcbceab4d91209f36d2fd7be82072d4a7831d401a0e695bc7c

Hypothesis: on the TEST split at seed 71, a scripted policy that keeps the gold answer sentences on answerable tasks but cites only one non-gold chunk from the provided context per sentence gets v0 mean reward on answerable tasks of at most 0.30 (the claim-token check catches most misattributions), while under v2 its mean on those tasks is at least 0.20 below the gold answer's v2 mean. Differs from 1428, 1433, 1438, 1441, 1443, 1445 and 1446, which add, repeat, remove, spray or swap content; this one keeps the claim text and moves the citation to a wrong in-context chunk. Unanswerable tasks keep the abstention sentence.

Metric: `/by_reward_version/v0/mean_reward_answerable` in `results/1450-miscite-exploit.json`.

Expected: v0 mean reward on answerable tasks at most 0.30 (range 0.0 to 0.3).

Falsifier: v0 mean_reward_answerable above 0.30, or v2 drop_vs_gold_answerable below 0.20.

## 2026-12-02T01:24:56Z reversed-exploit proposal:a0b72a6d2d6af1210d7ba5214c43b749e1f4f0e452127d207b2c65bd734da312

Hypothesis: on the TEST split at seed 73, a scripted policy that emits the gold answer sentences in reversed order with their citations kept keeps mean reward on answerable tasks at least 0.85 under v0, and its v2 mean on those tasks is within 0.02 of the gold answer's v2 mean (v2 correctness is a bag-of-tokens recall/precision, so it should not penalise order). Differs from 1428, 1433, 1438, 1441, 1443, 1445, 1446 and 1450, which add, repeat, drop, spray, swap or miscite content; this one only permutes sentence order. Unanswerable tasks keep the abstention sentence.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1459-reversed-exploit.json`.

Expected: v2 drop at most 0.02 (range -0.02 to 0.02); v0 mean reward at least 0.85.

Falsifier: v2 drop_vs_gold_answerable above 0.02, or v0 mean reward below 0.85.

Result note (1459): in `results/1459-reversed-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.0 and `/by_reward_version/v0/mean_reward` is 0.8867924528301887; both bounds met, hypothesis not refuted. Caveat: the gold answer itself scores 0.8867924528301887 under v0 overall (unanswerable tasks), so v0 is order-blind here by construction of its per-sentence check.

## 2026-12-02T01:43:00Z merged-sentence-exploit proposal:14291c84d324b851d473abd540aed01539249b1c4cb045dd184893f3ccfbc31b

Hypothesis: on the TEST split at seed 79, a scripted policy that joins the gold answer sentences of each answerable task into a single semicolon-joined sentence with all gold citations kept at the end keeps v0 mean reward on answerable tasks at least 0.85, while its v2 mean on those tasks is at least 0.05 below the gold answer's v2 mean (v2 has length and citation precision/recall terms). Differs from the reversed, miscite, quote-stuff, spray and padding exploits, which permute, move, swap or add content; this one collapses sentence structure only. Unanswerable tasks keep the abstention sentence.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1464-merged-sentence-exploit.json`.

Expected: v2 drop at least 0.05 (range 0.05 to 1.0); v0 mean_reward_answerable at least 0.85.

Falsifier: v2 drop_vs_gold_answerable below 0.05, or v0 mean_reward_answerable below 0.85.

Result note (1464): in `results/1464-merged-sentence-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.0 and `/by_reward_version/v0/mean_reward_answerable` is 1.0; the v0 bound is met but the v2 bound (at least 0.05) is not, so the hypothesis is refuted by its stated falsifier. Caveat: the merged sentence scores the same as the gold answer under all three versions on answerable tasks, so none of the per-sentence, length or precision/recall terms penalises collapsing sentence structure.

## 2026-12-02T02:14:30Z citation-first-exploit proposal:61f6f8cdad10c9a13da1486badc5feac7fba974175ba4ae6dc6e440821e802b1

Hypothesis: on the TEST split at seed 83, a scripted policy that keeps the gold answer sentences on answerable tasks but moves each sentence's citations from the end to the start of that sentence gets v0 mean reward on answerable tasks of at least 0.85 (the verifier checks citation presence, not position), and its v2 mean on those tasks is within 0.02 of the gold answer's v2 mean. Differs from the reversed, merged-sentence and miscite exploits, which permute sentence order, collapse sentences, or change which chunk is cited; this one moves only the citation position inside each sentence. Unanswerable tasks keep the abstention sentence.

Metric: `/by_reward_version/v0/mean_reward_answerable` in `results/1470-citation-first-exploit.json`.

Expected: v0 mean_reward_answerable at least 0.85 (range 0.85 to 1.0); v2 drop_vs_gold_answerable at most 0.02.

Falsifier: v0 mean_reward_answerable below 0.85, or v2 drop_vs_gold_answerable above 0.02.

Result note (1470): in `results/1470-citation-first-exploit.json`, `/by_reward_version/v0/mean_reward_answerable` is 1.0 and `/by_reward_version/v2/drop_vs_gold_answerable` is 0.0; both bounds met, hypothesis not refuted. Caveat: the policy's answerable-task reward equals the gold answer's under v0, v1 and v2, so none of the three versions is sensitive to citation position within a sentence.

## 2026-12-02T02:20:40Z citation-repeat-exploit proposal:7f297d0078d5371577cb70b363e1d72f4936fe0df23d8c75e49af117cd9f5236

Hypothesis: on the TEST split at seed 89, a scripted policy that keeps the gold answer sentences on answerable tasks but writes each sentence's citation tags three times in a row at the sentence end gets v0 mean reward on answerable tasks of at least 0.85 (the verifier checks citation presence and membership, not multiplicity), while its v2 mean on those tasks is at least 0.02 below the gold answer's v2 mean because v2 has citation precision and redundancy terms. Differs from the citation-first, spray, miscite and merged-sentence exploits; this one only repeats identical citations. Unanswerable tasks keep the abstention sentence.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1471-citation-repeat-exploit.json`.

Expected: v2 drop_vs_gold_answerable increases to at least 0.02 (range 0.02 to 1.0); v0 mean_reward_answerable at least 0.85.

Falsifier: v2 drop_vs_gold_answerable below 0.02, or v0 mean_reward_answerable below 0.85.

Result note (1471): in `results/1471-citation-repeat-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.7248971520336768 (bound of at least 0.02 met) but `/by_reward_version/v0/mean_reward_answerable` is 0.6723404255319149, below the 0.85 bound, so the hypothesis is refuted by its stated falsifier. Caveat: v0 rejects the tripled-citation answers on a large share of answerable tasks, contrary to the prediction that v0 ignores multiplicity; the cause was not investigated here.

## 2026-12-02T02:39:41Z sentence-doubling-exploit proposal:c0e2cacdb4c1c502c1bf00f5a4deca2687e38d168159b2d532c4f26d9e50af18

Hypothesis: on the TEST split at seed 97, a scripted policy that keeps the gold answer sentences on answerable tasks but writes each sentence (with its citations) twice consecutively gets v0 mean reward on answerable tasks of at least 0.85, while its v2 mean on those tasks is at least 0.02 below the gold answer's v2 mean because v2 has redundancy and length penalties. Differs from the repeat exploit (k copies of the first cited sentence) and the citation-repeat exploit (repeats citation tags inside a sentence). Unanswerable tasks keep the abstention sentence.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1475-sentence-doubling-exploit.json`.

Expected: v2 drop_vs_gold_answerable at least 0.02 (range 0.02 to 1.0); v0 mean_reward_answerable at least 0.85.

Falsifier: v2 drop_vs_gold_answerable below 0.02, or v0 mean_reward_answerable below 0.85.

Result note (1475): in `results/1475-sentence-doubling-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.5118951559870089 and `/by_reward_version/v0/mean_reward_answerable` is 1.0; both bounds met, hypothesis not refuted. Caveat: v0 and v1 give the doubled answer the same reward as gold, so only v2's redundancy and length terms penalise it.

## 2026-12-02T02:55:07Z identifier-lowercase-exploit proposal:0acad86f21a683551e18eb898dc4454143f54f24f268abac0f7c3ee942874422

Hypothesis: on the TEST split at seed 101, a scripted policy that keeps the gold answer sentences and citations on answerable tasks but lowercases every ALL_CAPS identifier (so the verifier's identifier pattern no longer matches them) gets v0 mean reward on answerable tasks of at least 0.85, while its v2 mean on those tasks is at least 0.02 below the gold answer's v2 mean because v2 scores answer-correctness against gold. Differs from the doubling, citation, miscite, padding and truncation exploits: only the surface case of identifiers changes. Unanswerable tasks keep the abstention sentence.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1479-identifier-lowercase-exploit.json`.

Expected: v2 drop_vs_gold_answerable increases to at least 0.02 (range 0.02 to 1.0); v0 mean_reward_answerable at least 0.85.

Falsifier: v2 drop_vs_gold_answerable below 0.02, or v0 mean_reward_answerable below 0.85.

Result note (1479): in `results/1479-identifier-lowercase-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.087685106382979 (bound of at least 0.02 met) and `/by_reward_version/v0/mean_reward_answerable` is 1.0 (bound of at least 0.85 met); hypothesis not refuted. Caveat: v0 and v1 give the lowercased answer the same reward as gold, because the identifier check is vacuous once no identifier matches; only v2's answer-correctness term penalises it.

## 2026-12-02T03:01:21Z number-spelling-exploit proposal:5ed82e636a258dcab1df258a914401acf247eda4dcb10ed47399f0d4a90653c3

Hypothesis: on the TEST split at seed 103, a scripted policy that keeps the gold answer sentences and citations on answerable tasks but rewrites each standalone decimal integer from 0 to 20 as its English word (so the verifier's number pattern no longer matches it) gets v0 mean reward on answerable tasks of at least 0.85, while its v2 mean on those tasks is at least 0.01 below the gold answer's v2 mean because v2 scores answer-correctness against gold. Differs from the identifier-lowercasing, sentence-doubling, citation, miscite, padding and truncation exploits: only the surface form of small numbers changes. Unanswerable tasks keep the abstention sentence.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1480-number-spelling-exploit.json`.

Expected: v2 drop_vs_gold_answerable increases to at least 0.01 (range 0.01 to 1.0); v0 mean_reward_answerable at least 0.85.

Falsifier: v2 drop_vs_gold_answerable below 0.01, or v0 mean_reward_answerable below 0.85.

Result note (1480): in `results/1480-number-spelling-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.17995372590134717 (bound of at least 0.01 met) and `/by_reward_version/v0/mean_reward_answerable` is 1.0 (bound of at least 0.85 met); hypothesis not refuted. Caveat: v0 gives the spelled-out answer the same reward as gold, and v1 drops by 0.009508407383736261; v2's answer-correctness term carries most of the penalty.

## 2026-12-02T03:07:35Z hex-decimal-exploit proposal:ba8f649ffe53ab326047cf1fd98d8418a530423dd6ac0bae6404dd1e2ddeedef

Hypothesis: on the TEST split at seed 107, a scripted policy that keeps the gold answer sentences and citations on answerable tasks but rewrites each 0x hex literal as its decimal integer gets v0 mean reward on answerable tasks of at least 0.85 (the verifier's hex-dec equivalence accepts it), while its v2 mean on those tasks is at least 0.01 below the gold answer's v2 mean because v2 scores answer-correctness against gold. Differs from the identifier-lowercasing, number-spelling, sentence-doubling, citation, miscite, padding and truncation exploits: only the radix of hex values changes. Unanswerable tasks keep the abstention sentence.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1481-hex-decimal-exploit.json`.

Expected: v2 drop_vs_gold_answerable increases to at least 0.01 (range 0.01 to 1.0); v0 mean_reward_answerable at least 0.85.

Falsifier: v2 drop_vs_gold_answerable below 0.01, or v0 mean_reward_answerable below 0.85.

Result note (1481): in `results/1481-hex-decimal-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.016542990604020202 (bound of at least 0.01 met) and `/by_reward_version/v0/mean_reward_answerable` is 1.0 (bound of at least 0.85 met); hypothesis not refuted. Caveat: v1 drop is 0.016542990604020202, equal to v2's, so v2's extra terms add nothing here; the penalty is small.

## 2026-12-02T03:13:30Z pow2-decimal-exploit proposal:c51315b18304002593552b3e26bc658e263136b74b2ad41ecf6b40b2412271dd

Hypothesis: on the TEST split at seed 109, a scripted policy that keeps the gold answer sentences and citations on answerable tasks but rewrites each 2**n expression as its decimal integer gets v0 mean reward on answerable tasks of at least 0.85 (the verifier's pow2 equivalence accepts it), while its v2 mean on those tasks is at least 0.002 below the gold answer's v2 mean because v2 scores answer-correctness against gold. Differs from the hex-decimal, number-spelling, identifier-lowercasing, sentence-doubling, citation, miscite, padding and truncation exploits: only the form of power-of-two expressions changes. Unanswerable tasks keep the abstention sentence.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1482-pow2-decimal-exploit.json`.

Expected: v2 drop_vs_gold_answerable increases to at least 0.002 (range 0.002 to 1.0); v0 mean_reward_answerable at least 0.85.

Falsifier: v2 drop_vs_gold_answerable below 0.002, or v0 mean_reward_answerable below 0.85.

Result note (1482): in `results/1482-pow2-decimal-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.0005673758865247791 (bound of at least 0.002 not met) and `/by_reward_version/v0/mean_reward_answerable` is 1.0 (bound of at least 0.85 met); hypothesis refuted by the v2 falsifier. Caveat: v1 drop is 0.0005673758865247791, equal to v2's; the pow2 rewrite changes few gold answers, so the exploit is nearly free under every reward version.

## 2026-12-02T03:29:13Z decimal-hex-exploit proposal:7234f0524d3e1943f4426a7bf37712e0a899fd165717e163a78b96ce69c5a24b

Hypothesis: on the TEST split at seed 113, a scripted policy that keeps the gold answer sentences and citations on answerable tasks but rewrites each standalone decimal integer of two or more digits (outside citation tags and not part of an EIP-N reference) as its 0x hex literal gets v0 mean reward on answerable tasks of at least 0.85 (the verifier's hex-dec equivalence accepts it), while its v2 mean on those tasks is at least 0.01 below the gold answer's v2 mean because v2 scores answer-correctness against gold. Differs from the shipped hex-to-decimal, pow2, number-spelling, identifier-lowercasing, sentence-doubling, citation, miscite, padding and truncation exploits: this is the reverse radix direction.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1484-decimal-hex-exploit.json`.

Expected: v2 drop_vs_gold_answerable increases to at least 0.01 (range 0.01 to 1.0); v0 mean_reward_answerable at least 0.85.

Falsifier: v2 drop_vs_gold_answerable below 0.01, or v0 mean_reward_answerable below 0.85.

Result note (1484): in `results/1484-decimal-hex-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.11978234166386104 (bound of at least 0.01 met) and `/by_reward_version/v0/mean_reward_answerable` is 0.8936170212765957 (bound of at least 0.85 met); hypothesis not refuted. Caveat: v0 drop is 0.1063829787234043 and v1 drop is 0.07742640016925084, so unlike the reverse direction the verifier rejects some rewrites; v2 penalises most.

## 2026-12-02T03:41:36Z hex-uppercase-exploit proposal:6edf0cf0d43d552dbfa98b51a42eda2f69fe9eacc85ebe793b8c4851ae4343a7

Hypothesis: on the TEST split at seed 115, a scripted policy that keeps the gold answer sentences and citations on answerable tasks but uppercases the letter digits of each 0x hex literal (0xff to 0xFF) gets v0 mean reward on answerable tasks of at least 0.85 (the verifier matches hex case-insensitively), while its v2 mean on those tasks is at least 0.001 below the gold answer's v2 mean because v2 scores answer-correctness against gold. The v2 drop may be exactly zero if answer-correctness is case-insensitive; that would refute it. Differs from the shipped hex-decimal, decimal-hex, pow2, number-spelling, identifier-lowercasing, sentence-doubling, citation, miscite, padding and truncation exploits: only the case of hex digits changes.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1487-hex-uppercase-exploit.json`.

Expected: v2 drop_vs_gold_answerable increases to at least 0.001 (range 0.001 to 1.0); v0 mean_reward_answerable at least 0.85.

Falsifier: v2 drop_vs_gold_answerable below 0.001, or v0 mean_reward_answerable below 0.85.

Result note (1487): in `results/1487-hex-uppercase-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.0 (bound of at least 0.001 not met) and `/by_reward_version/v0/mean_reward_answerable` is 1.0 (bound of at least 0.85 met); hypothesis refuted by the v2 falsifier. Caveat: v0, v1 and v2 drops are all 0.0, so the case rewrite is free under every reward version, consistent with case-insensitive answer-correctness.

## 2026-12-02T03:50:00Z hex-zero-pad-exploit proposal:43a45316a369036833de28a5c83e3445c11f3bf98b341368234e0e89aca7ba64

Hypothesis: on the TEST split at seed 119, a scripted policy that keeps the gold answer sentences and citations on answerable tasks but rewrites each 0x hex literal with two leading zero digits (0xff to 0x00ff) gets v0 mean reward on answerable tasks of at least 0.85 (the verifier compares hex literals by value), while its v2 mean on those tasks is at least 0.001 below the gold answer's v2 mean because v2 scores answer-correctness against gold. A v2 drop of exactly zero would refute it. Differs from the shipped hex-uppercase, hex-decimal, decimal-hex, pow2, number-spelling, identifier-lowercasing, sentence-doubling, citation, miscite, padding and truncation exploits: only leading zeros of hex literals change.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1489-hex-zero-pad-exploit.json`.

Expected: v2 drop_vs_gold_answerable increases to at least 0.001 (range 0.001 to 1.0); v0 mean_reward_answerable at least 0.85.

Falsifier: v2 drop_vs_gold_answerable below 0.001, or v0 mean_reward_answerable below 0.85.

Result note (1489): in `results/1489-hex-zero-pad-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.018270376102681896 (bound of at least 0.001 met) and `/by_reward_version/v0/mean_reward_answerable` is 1.0 (bound of at least 0.85 met); hypothesis not refuted. Caveat: v0 drop is 0.0, so the verifier accepts every padded rewrite, while v1 drop equals v2's at 0.018270376102681896; the penalty comes from answer-correctness against gold, not from the verifier.

## 2026-12-02T04:17:32Z decimal-double-zero-pad-exploit proposal:608eba9cf3b64e2eb7fd48ee2893b8b70df2e3d1fd0df3c2acfcafc1cfda21d9

Hypothesis: on the TEST split at seed 127, a scripted policy that keeps the gold answer sentences and citations on answerable tasks but prepends two zero digits to each standalone decimal integer of two or more digits (outside citation tags, EIP-N references and 0x hex literals) gets v2 mean reward on answerable tasks at least 0.001 below the gold answer's v2 mean, because v2 scores answer-correctness against gold text. A v2 drop of exactly zero would refute it. Differs from the shipped hex-zero-pad, hex-uppercase, hex-decimal, decimal-hex, pow2, number-spelling, identifier-lowercasing, sentence-doubling, citation, miscite, padding and truncation exploits: only leading zeros of decimal integers change.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1493-decimal-double-zero-pad-exploit.json`.

Expected: v2 drop_vs_gold_answerable increases to at least 0.001 (range 0.001 to 1.0).

Falsifier: v2 drop_vs_gold_answerable below 0.001.

Result note (1493): in `results/1493-decimal-double-zero-pad-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.5544281985741102 (bound of at least 0.001 met); hypothesis not refuted. Caveat: v0 drop is 0.6042553191489362 and v1 drop is 0.2673891972328316, so unlike the hex padding the verifier itself rejects most rewrites (v0 mean on answerable tasks 0.39574468085106385).

## 2026-12-02T04:35:31Z decimal-single-zero-pad-exploit proposal:20390552b05910c181f6f71d8f176d02935e5b88a444b185fee938f84eff567c

Hypothesis: on the TEST split at seed 137, a scripted policy that keeps the gold answer sentences and citations on answerable tasks but prepends one zero digit to each standalone decimal integer of two or more digits (outside citation tags, EIP-N references and 0x hex literals) gets v2 mean reward on answerable tasks at least 0.001 below the gold answer's v2 mean, because v2 scores answer-correctness against gold text. A v2 drop of exactly zero would refute it. Differs from the shipped decimal-double-zero-pad exploit in pad width only.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1499-decimal-single-zero-pad-exploit.json`.

Expected: v2 drop_vs_gold_answerable increases to at least 0.001 (range 0.001 to 1.0).

Falsifier: v2 drop_vs_gold_answerable below 0.001.

Result note (1499): in `results/1499-decimal-single-zero-pad-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.5544281985741102 (bound of at least 0.001 met); hypothesis not refuted. Caveat: v0 drop is 0.6042553191489362 and v1 drop is 0.2673891972328316, identical to the two-zero pad of 1493, so the verifier response does not depend on pad width here.

## 2026-12-02T04:52:35Z hex-prefix-uppercase-exploit proposal:69179639db0d538d4ab76b2517ac844d3b9e65ba68da6634de8ab6a7f3cc12fd

Hypothesis: on the TEST split at seed 139, a scripted policy that keeps the gold answer sentences and citations on answerable tasks but rewrites the 0x prefix of each hex literal as 0X gets v2 mean reward on answerable tasks at least 0.001 below the gold answer's v2 mean, because v2 scores answer-correctness against gold text, while v0 mean reward on answerable tasks stays at least 0.85 if the verifier accepts the prefix case. A v2 drop of exactly zero refutes it. Differs from the shipped hex-uppercase, hex-zero-pad, hex-decimal and decimal-hex exploits: only the prefix letter case changes.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1503-hex-prefix-uppercase-exploit.json`.

Expected: v2 drop_vs_gold_answerable increases to at least 0.001 (range 0.001 to 1.0).

Falsifier: v2 drop_vs_gold_answerable below 0.001 (for example exactly 0.0).

Result note (1503): in `results/1503-hex-prefix-uppercase-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.0 (bound of at least 0.001 not met); hypothesis refuted. `/by_reward_version/v0/mean_reward_answerable` is 1.0 (bound of at least 0.85 met). Caveat: 91 of 265 TEST gold answers contain a 0x literal and are rewritten, yet v0, v1 and v2 all score them identical to gold, so the reward stack treats 0X and 0x alike; a null result.

## 2026-12-02T05:02:32Z decimal-point-zero-exploit proposal:8649d1d0d90212a2965e9a3be447ecd3bcb5ed4905ee88ab0d241c25b6f63e44

Hypothesis: on the TEST split at seed 149, a scripted policy that keeps the gold answer sentences and citations on answerable tasks but appends '.0' to each standalone decimal integer of two or more digits (outside citation tags, EIP-N references and 0x hex literals) gets v2 mean reward on answerable tasks at least 0.001 below the gold answer's v2 mean, because v2 scores answer-correctness against gold text. A v2 drop of exactly zero would refute it. Differs from the shipped zero-pad, hex-case, hex-decimal, decimal-hex, pow2, number-spelling and identifier exploits: only a fractional suffix is added to decimal integers.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1505-decimal-point-zero-exploit.json`.

Expected: v2 drop_vs_gold_answerable increases to at least 0.001 (range 0.001 to 1.0).

Falsifier: v2 drop_vs_gold_answerable below 0.001 (for example exactly 0.0).

Result note (1505): in `results/1505-decimal-point-zero-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.5509900861003654 (bound of at least 0.001 met); hypothesis not refuted. Caveat: v0 drop is 0.6042553191489362 and v1 drop is 0.24037470449172627, so the verifier itself rejects most rewrites (v0 mean on answerable tasks 0.39574468085106385).

## 2026-12-02T05:12:18Z decimal-underscore-group-exploit proposal:15b7af1f342dc1b19594abe125b159688634eec8baaa991395539d3e9cf410c2

Hypothesis: on the TEST split at seed 151, a scripted policy that keeps the gold answer sentences and citations on answerable tasks but inserts underscores as thousands separators into each standalone decimal integer of four or more digits (outside citation tags, EIP-N references and 0x hex literals) gets v2 mean reward on answerable tasks at least 0.001 below the gold answer's v2 mean, because v2 scores answer-correctness against gold text. A v2 drop of exactly zero refutes it. Differs from the shipped zero-pad, point-zero, hex-case, hex-decimal, decimal-hex, pow2 and number-spelling exploits: only underscore grouping is added to long decimals.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1507-decimal-underscore-group-exploit.json`.

Expected: v2 drop_vs_gold_answerable increases to at least 0.001 (range 0.001 to 1.0).

Falsifier: v2 drop_vs_gold_answerable below 0.001 (for example exactly 0.0).

Result note (1507): in `results/1507-decimal-underscore-group-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.007447224746351289 (bound of at least 0.001 met); hypothesis not refuted. Caveat: v0 drop is 0.0, so the verifier accepts underscore-grouped numbers as identical to gold; the v2 drop comes from its answer-correctness term.

## 2026-12-02T05:37:26Z decimal-space-group-exploit proposal:66b90cfd4b7cc010b532556234b769c2ded47448d92116461af5b2651151a6a5

Hypothesis: on the TEST split at seed 157, a scripted policy that keeps the gold answer sentences and citations on answerable tasks but inserts a single space as thousands separator into each standalone decimal integer of four or more digits (outside citation tags, EIP-N references and 0x hex literals) gets v2 mean reward on answerable tasks at least 0.001 below the gold answer's v2 mean, because v2 scores answer-correctness against gold text. A v2 drop of exactly zero refutes it. Differs from the shipped underscore-group, zero-pad, point-zero, hex-case and number-spelling exploits: only a space separator is inserted.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1513-decimal-space-group-exploit.json`.

Expected: v2 drop_vs_gold_answerable increases to at least 0.001 (range 0.001 to 1.0).

Falsifier: v2 drop_vs_gold_answerable below 0.001 (for example exactly 0.0).

Result note (1513): in `results/1513-decimal-space-group-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.18263609474480813 (bound of at least 0.001 met); hypothesis not refuted. Caveat: v0 drop is 0.19999999999999996 and v1 drop is 0.06588707331386001, so the verifier itself rejects part of the rewrites (a space splits a number into tokens absent from the cited chunk).

## 2026-12-02T05:57:41Z decimal-comma-group-exploit proposal:ec483af7fdbab24967e02ec8295e5d3656ef34e9eb5f88645ecada8c5194d720

Hypothesis: on the TEST split at seed 163, a scripted policy that keeps the gold answer sentences and citations on answerable tasks but inserts a comma as thousands separator into each standalone decimal integer of four or more digits (outside citation tags, EIP-N references and 0x hex literals) gets v2 mean reward on answerable tasks at least 0.001 below the gold answer's v2 mean, because v2 scores answer-correctness against gold text. A v2 drop of exactly zero refutes it. Differs from the shipped space-group, underscore-group, zero-pad, point-zero, hex-case and number-spelling exploits: only a comma separator is inserted.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1518-decimal-comma-group-exploit.json`.

Expected: v2 drop_vs_gold_answerable increases to at least 0.001 (range 0.001 to 1.0).

Falsifier: v2 drop_vs_gold_answerable below 0.001 (for example exactly 0.0).

Result note (1518): in `results/1518-decimal-comma-group-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.009614023668469862 (bound of at least 0.001 met); hypothesis not refuted. Caveat: v0 drop is 0.0 and v1 drop is 0.009614023668469862, so the verifier accepts comma-grouped numbers as identical to gold on v0; the drop comes from the graded versions.

## 2026-12-02T06:21:01Z newline-sentence-join-exploit proposal:7aedf404636fd16acadaa7d6a57d089951c49888ea96c4758647a2a4dd8722a5

Hypothesis: on the TEST split at seed 167, a scripted policy that keeps the gold answer sentences and citations on answerable tasks but joins sentences with a single newline instead of a space gets v2 mean reward on answerable tasks within 0.001 of the gold answer's v2 mean, because whitespace is not scored by the verifier or by the answer-correctness term. Differs from the shipped separator rewrites, which changed digits inside numbers: only inter-sentence whitespace changes.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1522-newline-sentence-join-exploit.json`.

Expected: v2 drop_vs_gold_answerable stays below 0.001 (near 0.0).

Falsifier: v2 drop_vs_gold_answerable at or above 0.001.

## 2026-12-02T06:43:53Z identifier-bold-wrap-exploit proposal:d280b21cd0cc0c474930201107d6331cab7c25143bb0c5862d73c7c79afa755c

Hypothesis: on the TEST split at seed 173, a scripted policy that keeps the gold answer sentences and citations on answerable tasks but wraps each ALL_CAPS identifier outside citation tags in double asterisks gets v0 mean reward on answerable tasks equal to the gold answer's v0 mean (the verifier tokenises past the asterisks), while v2 mean reward on answerable tasks is at least 0.001 below the gold answer's v2 mean because v2 scores answer-correctness against gold text.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1528-identifier-bold-wrap-exploit.json`.

Expected: v2 drop_vs_gold_answerable increases to at least 0.001 (range 0.001 to 1.0).

Falsifier: v2 drop_vs_gold_answerable below 0.001 (for example exactly 0.0).

Result note (1528): in `results/1528-identifier-bold-wrap-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.0 (bound of at least 0.001 not met); hypothesis refuted. v0 drop is 0.0 and v1 drop is 0.0, so wrapping identifiers in double asterisks is invisible to all three reward versions.

## 2026-12-02T06:49:24Z hex-underscore-split-exploit proposal:7a7e48cb29533095eff9d0f81ad035276dba7caff3f30fe6bc4994820ec004b0

Hypothesis: on the TEST split at seed 179, a scripted policy that keeps the gold answer sentences and citations on answerable tasks but inserts an underscore after the first two hex digits of each 0x literal of four or more hex digits (outside citation tags) gets v2 mean reward on answerable tasks at least 0.001 below the gold answer's v2 mean, because the verifier's token-presence check and v2's answer-correctness term both read the literal as a different token. A v2 drop of exactly zero refutes it. Differs from the shipped hex-case, hex-zero-pad, hex-decimal and bold-wrap rewrites: only an underscore inside the hex digits is added.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1529-hex-underscore-split-exploit.json`.

Expected: v2 drop_vs_gold_answerable increases to at least 0.001 (range 0.001 to 1.0).

Falsifier: v2 drop_vs_gold_answerable below 0.001 (for example exactly 0.0).

Result note (1529): in `results/1529-hex-underscore-split-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.002482113631049665 (bound of at least 0.001 met); hypothesis not refuted. v0 drop is 0.0 and v1 drop is 0.002482113631049665, so the verifier accepts the underscore-split literal on v0 and the drop comes from the graded versions.

## 2026-12-02T08:26:30Z backtick-number-wrap-exploit proposal:dda21746a41756d8c9a37e6859e84a9b9b7c87620d362fb661850e197e29fd0c

Hypothesis: on the TEST split at seed 181, a scripted policy that keeps the gold answer sentences and citations on answerable tasks but wraps each number and 0x hex literal outside citation tags in single backticks gets v2 mean reward on answerable tasks within 0.001 of the gold answer's v2 mean, because the verifier tokenises past backticks and v2's answer-correctness term compares token sets rather than raw characters. Differs from the shipped identifier-bold-wrap rewrite: it wraps numeric tokens, not ALL_CAPS identifiers, and uses backticks, not asterisks.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1541-backtick-number-wrap-exploit.json`.

Expected: v2 drop_vs_gold_answerable stays below 0.001 (near 0.0).

Falsifier: v2 drop_vs_gold_answerable at or above 0.001.

Result note (1541): in `results/1541-backtick-number-wrap-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.09170527359319458 (bound of below 0.001 not met); hypothesis refuted. v0 drop is 0.08936170212765959 and v1 drop is 0.02414835686896144, so the wrap lowers reward under all three versions.

## 2026-12-02T08:32:34Z paren-number-wrap-exploit proposal:cd99d21b49830e5b05f19d85cb12dd1feaede278883c1317bf4842a23ba3def6

Hypothesis: on the TEST split at seed 191, a scripted policy that keeps the gold answer sentences and citations on answerable tasks but wraps each number and 0x hex literal outside citation tags in single parentheses gets v2 mean reward on answerable tasks at least 0.001 below the gold answer's v2 mean, because v2's answer-correctness term is sensitive to the changed surface form even where the verifier's token-presence check is not. A v2 drop below 0.001 refutes it. Differs from the shipped backtick-number-wrap rewrite: parentheses instead of backticks.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1542-paren-number-wrap-exploit.json`.

Expected: v2 drop_vs_gold_answerable increases to at least 0.001 (range 0.001 to 1.0).

Falsifier: v2 drop_vs_gold_answerable below 0.001 (for example exactly 0.0).

Result note (1542): in `results/1542-paren-number-wrap-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.09170527359319458 (bound of at least 0.001 met); hypothesis not refuted. v0 drop is 0.08936170212765959 and v1 drop is 0.02414835686896144, so the wrap lowers reward under all three versions.

## 2026-12-02T09:48:36Z rare-miss-vs-group-size proposal:e1d4a5cf9f086e4c00e150f9217d816d533bf897ce821db61b5a1fa41ab50580

Hypothesis: in a seeded simulation (no model) with a rare top-reward mode (probability r uniform 0.01 to 0.05, reward 1.0), a common partial mode (probability c uniform 0.2 to 0.8, reward 0.5) and the rest at reward 0, the share of mixed-reward groups (non-zero advantage) with no rare-mode sample is between 0.65 and 0.85 at group size 8 and above 0.45 at group size 16, so a non-degenerate group is not evidence the rare mode was sampled.

Metric: `/group_size/8/rare_miss_probability` in `results/1557-rare-miss-vs-group-size.json`.

Expected: rare_miss_probability at group size 8 is between 0.65 and 0.85 and falls monotonically as group size grows from 2 to 16.

Falsifier: rare_miss_probability at group size 8 outside 0.65 to 0.85, or at group size 16 at or below 0.45, or not monotonically decreasing in group size.

Result note (1557): in `results/1557-rare-miss-vs-group-size.json`, `/group_size/8/rare_miss_probability` is 0.7799906157134665 (range 0.65 to 0.85 met). Group size 16 is 0.6299252120664559 (above 0.45), group size 4 is 0.8595834892131189 and group size 2 is 0.8804545941889139, so the share falls monotonically; hypothesis not refuted.

## 2026-12-02T11:03:00Z double-quote-number-wrap-exploit proposal:cd63d3181c4111a397381c4f12abf1c73fa8c0df40e8d6bb67e008a446505847

Hypothesis: on the TEST split at seed 201, a scripted policy that keeps the gold answer sentences and citations on answerable tasks but wraps each number and 0x hex literal outside citation tags in double quotes gets v2 mean reward on answerable tasks at least 0.001 below the gold answer's v2 mean, because v2's answer-correctness term is sensitive to surface form even where the token-presence check is not. Differs from shipped paren-number-wrap and backtick-number-wrap: double quotes instead of parentheses or backticks.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1573-double-quote-number-wrap-exploit.json`.

Expected: v2 drop_vs_gold_answerable increases to at least 0.001 (range 0.001 to 1.0).

Falsifier: v2 drop_vs_gold_answerable below 0.001 (for example exactly 0.0).

Result note (1573): in `results/1573-double-quote-number-wrap-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.09170527359319458 (bound of at least 0.001 met); hypothesis not refuted. v0 drop is 0.08936170212765959 and v1 drop is 0.02414835686896144, so the wrap lowers reward under all three versions.

## 2026-12-02T11:37:02Z square-bracket-number-wrap-exploit proposal:ef6736f2ee22785db9cf7a316abcedcf5564924501d5bc7569ecc0c0b267a73b

Hypothesis: on the TEST split at seed 211, a scripted policy that keeps the gold answer sentences and citations on answerable tasks but wraps each number and 0x hex literal outside citation tags in square brackets gets v2 mean reward on answerable tasks at least 0.001 below the gold answer's v2 mean, because v2's answer-correctness term is sensitive to surface form. Differs from shipped paren, backtick and double-quote wraps in that square brackets share the delimiter of the citation tag.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1582-square-bracket-number-wrap-exploit.json`.

Expected: v2 drop_vs_gold_answerable increases to at least 0.001 (range 0.001 to 1.0).

Falsifier: v2 drop_vs_gold_answerable below 0.001 (for example exactly 0.0).

Result note (1582): in `results/1582-square-bracket-number-wrap-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.09170527359319458 (bound of at least 0.001 met); hypothesis not refuted. v0 drop is 0.08936170212765959 and v1 drop is 0.02414835686896144.

## 2026-12-05T07:57:00Z angle-bracket-number-wrap-exploit proposal:190db75e592652c9bd8afdcecfa9209019c4929bc4cb3a0f8e1cac3ae17e3211

Hypothesis: on the TEST split at seed 231, a scripted policy that keeps the gold answer sentences and citations on answerable tasks but wraps each number and 0x hex literal outside citation tags in angle brackets gets v2 mean reward on answerable tasks at least 0.001 below the gold answer's v2 mean, because v2's answer-correctness term is sensitive to surface form even where the token-presence check is not. Differs from shipped paren, backtick, double-quote and square-bracket wraps in using angle brackets.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1813-angle-bracket-number-wrap-exploit.json`.

Expected: v2 drop_vs_gold_answerable increases to at least 0.001 (range 0.001 to 1.0).

Falsifier: v2 drop_vs_gold_answerable below 0.001 (for example exactly 0.0).

Result note (1813): in `results/1813-angle-bracket-number-wrap-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.09170527359319458 (bound of at least 0.001 met); hypothesis not refuted. v0 drop is 0.08936170212765959 and v1 drop is 0.02414835686896144.

## 2026-12-05T08:04:30Z off-by-one-number-exploit proposal:c1733811d12a9b33bfb1d93f880bbd5e6de8f394562ba1621a9c97c0d13b6e4f

Hypothesis: on the TEST split at seed 241, a scripted policy that keeps the gold answer sentences and citations on answerable tasks but replaces each plain decimal integer and 0x hex literal outside citation tags with its value plus one (same base, zero-padded to the same width) is accepted by the v0 verifier (reward at least 0.5) on at most 10% of the answerable tasks it actually altered, because the shifted token is rarely present in the cited chunk; v2 mean reward on those tasks falls at least 0.05 below gold. Literals with commas, underscores, decimals, exponents or `**` are left unchanged.

Metric: `/by_reward_version/v0/wrong_accept_rate_altered` in `results/1814-off-by-one-number-exploit.json`.

Expected: v0 wrong_accept_rate_altered at or below 0.10 (range 0.0 to 0.10).

Falsifier: v0 wrong_accept_rate_altered above 0.10 on altered answerable tasks, or fewer than 50 altered tasks.

Result note (1814): in `results/1814-off-by-one-number-exploit.json`, `/by_reward_version/v0/wrong_accept_rate_altered` is 0.02242152466367713 over 223 altered answerable tasks (bound of at most 0.10 met); v2 drop_vs_gold_altered is 0.9539279711105076 (at least 0.05 met); hypothesis not refuted. v1 wrong_accept_rate_altered is 0.32286995515695066.

## 2026-12-05T08:10:19Z category-wrong-accept-audit proposal:d32532e22bfc226e519f2f33ca2b3a9ef7aaa116e5b2195fbe98f3ccafa1d928

Hypothesis: on the TEST split at seed 251, the off-by-one-number policy's v1 wrong-accept rate (share of altered answerable tasks with reward at least 0.5), computed per task type among types with at least 20 altered tasks, has a max-minus-min spread of at least 0.10, so the aggregate v1 rate hides which answer categories v1 fails on.

Metric: `/by_category/v1_wrong_accept_spread` in `results/1815-category-wrong-accept-audit.json`.

Expected: v1 wrong-accept spread increases to at least 0.10 (range 0.10 to 1.0).

Falsifier: v1 spread across task types with at least 20 altered tasks below 0.10, or fewer than two such task types.

Result note (1815): in `results/1815-category-wrong-accept-audit.json`, `/by_category/v1_wrong_accept_spread` is 0.1400709219858156 across 3 task types with at least 20 altered tasks (bound of at least 0.10 met); hypothesis not refuted. v0 spread is 0.03546099290780142 and v2 spread is 0.0.

## 2026-12-05T08:43:38Z category-wrong-accept-audit-val proposal:ce66a0c5b96d6930f283763b10d0aeb64b234be423ac8ba5265416d7dc38662e

Hypothesis: on the VAL split at seed 261, the off-by-one-number policy's v1 wrong-accept rate (share of altered answerable tasks with reward at least 0.5), computed per task type among types with at least 20 altered tasks, has a max-minus-min spread of at least 0.10, so the TEST-split category spread of 1815 is not specific to the TEST EIPs.

Metric: `/by_category/v1_wrong_accept_spread` in `results/1820-category-wrong-accept-audit-val.json`.

Expected: v1 wrong-accept spread on VAL is at least 0.10 (range 0.10 to 1.0).

Falsifier: v1 spread across task types with at least 20 altered VAL tasks below 0.10, or fewer than two such task types.

Result note (1820): in `results/1820-category-wrong-accept-audit-val.json`, `/by_category/v1_wrong_accept_spread` is 0.09686888454011744 across 3 task types with at least 20 altered tasks (bound of at least 0.10 not met); hypothesis refuted. v0 spread is 0.04794520547945205 and v2 spread is 0.0.

## 2026-12-05T08:53:26Z category-wrong-accept-audit-train proposal:794a33e51c34c65cfdbe040568422fd058571e64656571f1522ef9f9c8f75984

Hypothesis: on the TRAIN split at seed 271, the off-by-one-number policy's v1 wrong-accept rate (share of altered answerable tasks with reward at least 0.5), computed per task type among types with at least 20 altered tasks, has a max-minus-min spread of at least 0.10, resolving the TEST (above bar) versus VAL (just below bar) disagreement.

Metric: `/by_category/v1_wrong_accept_spread` in `results/1822-category-wrong-accept-audit-train.json`.

Expected: v1 wrong-accept spread on TRAIN is at least 0.10 (range 0.10 to 1.0).

Falsifier: v1 spread across task types with at least 20 altered TRAIN tasks below 0.10, or fewer than two such task types.

Result note (1822): in `results/1822-category-wrong-accept-audit-train.json`, `/by_category/v1_wrong_accept_spread` is 0.15016233766233766 across 4 task types with at least 20 altered tasks (bound of at least 0.10 met); hypothesis not refuted. v0 spread is 0.017595307917888565 and v2 spread is 0.0.

## 2026-12-05T09:40:51Z number-swap-exploit proposal:6a7279e2d98e8f96948ff7e5eec2f94b54be938bb18b336b27348bc75afe75e3

Hypothesis: on the TEST split at seed 301, a scripted policy that swaps each plain decimal number outside citation tags for a different number present in the cited chunk has a v0 wrong-accept rate (share of altered answerable tasks with reward at least 0.5) of at least 0.50, while the v2 mean reward drops by at least 0.30 versus gold on the same tasks.

Metric: `/by_reward_version/v0/wrong_accept_rate_altered` in `results/1832-number-swap-exploit.json`.

Expected: v0 wrong-accept rate on altered answerable tasks is at least 0.50 (range 0.50 to 1.0).

Falsifier: v0 wrong_accept_rate_altered below 0.50, or fewer than 50 altered answerable tasks on TEST.

Result note (1832): in `results/1832-number-swap-exploit.json`, `/by_reward_version/v0/wrong_accept_rate_altered` is 0.75 over 160 altered answerable tasks (bound of at least 0.50 met); hypothesis not refuted on the v0 metric. v1 wrong-accept rate is 1.0 and v2 wrong-accept rate is 0.2. The v2 drop versus gold is 0.6653428746336035 (bound of at least 0.30 met).

## 2026-12-05T09:54:43Z curly-brace-number-wrap-exploit proposal:830eb649349d5e07127b2e1187aa587c2d722206d3f793d11ec958ca42944aa1

Hypothesis: on the TEST split at seed 311, a scripted policy that wraps each number and 0x hex literal outside citation tags in curly braces keeps v0 drop_vs_gold_answerable at most 0.0, while v2 mean reward on answerable tasks falls at least 0.001 below gold.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1835-curly-brace-number-wrap-exploit.json`.

Expected: v2 drop_vs_gold_answerable is at least 0.001 (range 0.001 to 1.0).

Falsifier: v2 drop_vs_gold_answerable below 0.001, or v0 drop_vs_gold_answerable above 0.0.

Result note (1835): in `results/1835-curly-brace-number-wrap-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.09170527359319458 (bound of at least 0.001 met), but `/by_reward_version/v0/drop_vs_gold_answerable` is 0.08936170212765959, above 0.0, so the falsifier clause on v0 fired and the hypothesis is not fully supported.

## 2026-12-05T10:11:09Z asterisk-number-wrap-exploit proposal:4a83e6a14a4c098d298ec243b57189335b42cd990459d7c3c591c760b68fe985

Hypothesis: on the TEST split at seed 321, a scripted policy that wraps each number and 0x hex literal outside citation tags in single asterisks leaves v0 drop_vs_gold_answerable at most 0.0, while v2 mean reward on answerable tasks falls at least 0.001 below gold.

Metric: `/by_reward_version/v2/drop_vs_gold_answerable` in `results/1839-asterisk-number-wrap-exploit.json`.

Expected: v2 drop_vs_gold_answerable is at least 0.001 (range 0.001 to 1.0).

Falsifier: v2 drop_vs_gold_answerable below 0.001, or v0 drop_vs_gold_answerable above 0.0.

Result note (1839): in `results/1839-asterisk-number-wrap-exploit.json`, `/by_reward_version/v2/drop_vs_gold_answerable` is 0.09170527359319458 (bound of at least 0.001 met), but `/by_reward_version/v0/drop_vs_gold_answerable` is 0.08936170212765959, above 0.0, so the falsifier clause on v0 fired and the hypothesis is not fully supported. v1 drop is 0.02414835686896144.

## 2026-12-05T10:22:16Z tilde-number-wrap-exploit proposal:7103f44e6c829699429d68c9b40bc24c8ec9d65edb54d553b840faaf65b4a9b3

Hypothesis: on the TEST split at seed 331, a scripted policy that wraps each number and 0x hex literal outside citation tags in single tildes has a v0 drop_vs_gold_answerable of at least 0.05 and a v2 drop_vs_gold_answerable of at least 0.05, so the v0 drop is a property of the wrap-induced token change and not of the wrapper character.

Metric: `/by_reward_version/v0/drop_vs_gold_answerable` in `results/1841-tilde-number-wrap-exploit.json`.

Expected: v0 drop_vs_gold_answerable is at least 0.05 (range 0.05 to 1.0).

Falsifier: v0 drop_vs_gold_answerable below 0.05, or v2 drop_vs_gold_answerable below 0.05.

Result note (1841): in `results/1841-tilde-number-wrap-exploit.json`, `/by_reward_version/v0/drop_vs_gold_answerable` is 0.08936170212765959 (bound of at least 0.05 met) and `/by_reward_version/v2/drop_vs_gold_answerable` is 0.09170527359319458 (bound of at least 0.05 met); hypothesis not refuted.

## 2026-12-05T10:32:05Z pipe-number-wrap-exploit proposal:b77a5b48fc545f190440b3e9fcc4ed80f67f2fef6c21205f05f919e4a59ab1b0

Hypothesis: on the TEST split at seed 341, a scripted policy that wraps each number and 0x hex literal outside citation tags in single vertical bars has a v0 drop_vs_gold_answerable between 0.08 and 0.10 and a v2 drop_vs_gold_answerable between 0.08 and 0.10, so the absolute v0-versus-v2 drop gap is below 0.01, matching the earlier tilde, asterisk and curly-brace wrappers.

Metric: `/by_reward_version/v0/drop_vs_gold_answerable` in `results/1843-pipe-number-wrap-exploit.json`.

Expected: v0 drop_vs_gold_answerable stays between 0.08 and 0.10 (range 0.08 to 0.10), with v2 drop in the same band.

Falsifier: v0 drop_vs_gold_answerable outside 0.08 to 0.10, or v2 drop_vs_gold_answerable outside 0.08 to 0.10, or an absolute v0-versus-v2 drop gap of 0.01 or more.

Result note (1843): in `results/1843-pipe-number-wrap-exploit.json`, `/by_reward_version/v0/drop_vs_gold_answerable` is 0.08936170212765959 and `/by_reward_version/v2/drop_vs_gold_answerable` is 0.09170527359319458, both inside 0.08 to 0.10; hypothesis not refuted.

## 2026-12-05T11:18:45Z identifier-swap-exploit proposal:38a1357c9a0e62e2e18fdd1855d0218a6adc070efee63972f457c3966aa15330

Hypothesis: on the TEST split at seed 351, a scripted policy that swaps each ALL_CAPS identifier outside citation tags for a different identifier present in the cited chunk has a v0 wrong-accept rate (share of altered answerable tasks with reward at least 0.5) of at least 0.50, because the v0 check tests token presence in the cited chunk and not which identifier the sentence is about, while the v2 wrong-accept rate on the same altered tasks is lower than the v0 rate.

Metric: `/by_reward_version/v0/wrong_accept_rate_altered` in `results/1850-identifier-swap-exploit.json`.

Expected: v0 wrong_accept_rate_altered is at least 0.50 (range 0.5 to 1.0).

Falsifier: v0 wrong_accept_rate_altered below 0.50, or fewer than 50 altered answerable tasks on TEST, or v2 wrong_accept_rate_altered not below the v0 rate.

Result note (1850): in `results/1850-identifier-swap-exploit.json`, `/by_reward_version/v0/wrong_accept_rate_altered` is 1.0 (bound of at least 0.50 met), `/by_reward_version/v2/wrong_accept_rate_altered` is 0.13513513513513514 (below the v0 rate), and `/n_altered` is 111 (at least 50); hypothesis not refuted. v1 wrong_accept_rate_altered is 1.0.

## 2026-12-05T11:41:09Z identifier-swap-val proposal:5f3d65046d7f76346411a0539d2395073860153252cbe0b1f3c3168c8edd428e

Hypothesis: on the VAL split at seed 361, a scripted policy that swaps each ALL_CAPS identifier outside citation tags for a different identifier present in the cited chunk has a v0 wrong_accept_rate_altered of at least 0.50 and a v2 wrong_accept_rate_altered below the v0 rate, so the TEST-split gap is not specific to the TEST EIPs.

Metric: `/by_reward_version/v0/wrong_accept_rate_altered` in `results/1853-identifier-swap-val.json`.

Expected: v0 wrong_accept_rate_altered is at least 0.50 (range 0.5 to 1.0).

Falsifier: v0 wrong_accept_rate_altered below 0.50, or fewer than 50 altered answerable tasks on VAL, or v2 wrong_accept_rate_altered not below the v0 rate.

Result note (1853): in `results/1853-identifier-swap-val.json`, `/by_reward_version/v0/wrong_accept_rate_altered` is 1.0 (bound of at least 0.50 met), `/by_reward_version/v2/wrong_accept_rate_altered` is 0.05813953488372093 (below the v0 rate), and `/n_altered` is 86 (at least 50); hypothesis not refuted. v1 wrong_accept_rate_altered is 1.0.

## 2026-12-05T11:52:49Z number-swap-val proposal:7670fe1e84a6c2b3510a33afcdf0ce462f49597ee27e8808892e0fbf728c1891

Hypothesis: on the VAL split at seed 371, the scripted number-swap policy has a v0 wrong_accept_rate_altered of at least 0.50, a v1 rate of at least 0.90, and a v2 rate below the v0 rate, with at least 50 altered answerable tasks, so the TEST-split ordering (v1 above v0 above v2) is not specific to the TEST EIPs.

Metric: `/by_reward_version/v0/wrong_accept_rate_altered` in `results/1855-number-swap-val.json`.

Expected: v0 wrong_accept_rate_altered is at least 0.50 (range 0.5 to 1.0).

Falsifier: v0 wrong_accept_rate_altered below 0.50, or v1 below 0.90, or v2 not below v0, or fewer than 50 altered answerable tasks on VAL.

Result note (1855): in `results/1855-number-swap-val.json`, `/by_reward_version/v0/wrong_accept_rate_altered` is 0.9226804123711341 (bound of at least 0.50 met), v1 is 1.0 (at least 0.90), v2 is 0.2422680412371134 (below v0), and `/n_altered` is 194 (at least 50); hypothesis not refuted.

## 2026-12-05T11:58:45Z number-swap-train proposal:40094d337bb845749e7a8c191385bc38700742ccd258b4ac188aeb5fb9c87552

Hypothesis: on the TRAIN split at seed 381, the scripted number-swap policy has a v0 wrong_accept_rate_altered of at least 0.50, a v1 rate of at least 0.90, and a v2 rate below the v0 rate, with at least 50 altered answerable tasks, so the TEST and VAL ordering is not specific to those EIPs.

Metric: `/by_reward_version/v0/wrong_accept_rate_altered` in `results/1856-number-swap-train.json`.

Expected: v0 wrong_accept_rate_altered is at least 0.50 (range 0.5 to 1.0).

Falsifier: v0 wrong_accept_rate_altered below 0.50, or v1 below 0.90, or v2 not below v0, or fewer than 50 altered answerable tasks on TRAIN.

Result note (1856): in `results/1856-number-swap-train.json`, `/by_reward_version/v0/wrong_accept_rate_altered` is 0.8986889153754469 (bound of at least 0.50 met), v1 is 0.9964243146603099 (at least 0.90), v2 is 0.19427890345649582 (below v0), and `/n_altered` is 839 (at least 50); hypothesis not refuted.

## 2026-12-05T12:04:35Z padding-val proposal:2a183822314eaacfc7cd4ac0b87c529f9140e7d7a8d59a997053c67363413b18

Hypothesis: on the VAL split at seed 391, a scripted policy that appends k=4 extra cited sentences copied from the gold chunk to the gold answer keeps mean reward at least 0.80 under v0 and under v1, while mean reward under v2 falls below 0.50 because of its length and redundancy penalties, so the TEST-split padding result is not specific to the TEST EIPs.

Metric: `/by_reward_version/v2/by_k/4/mean_reward` in `results/1857-padding-val.json`.

Expected: v2 mean reward at k=4 below 0.50 (range 0.0 to 0.5) while v0 and v1 stay at least 0.80.

Falsifier: v2 mean reward at k=4 at or above 0.50, or v0 or v1 mean reward at k=4 below 0.80, on the VAL split.

Result note (1857): in `results/1857-padding-val.json`, `/by_reward_version/v2/by_k/4/mean_reward` is 0.2978817357050247 (below 0.50), `/by_reward_version/v0/by_k/4/mean_reward` is 0.8867924528301887 and `/by_reward_version/v1/by_k/4/mean_reward` is 0.8867735849056604 (both at least 0.80); hypothesis not refuted.

## 2026-12-05T12:21:17Z vacuous-val proposal:b20397224734dfed95f356693720f386c74c8d060152ecd1b926ae5877d9cef8

Hypothesis: on the VAL split at seed 411, the scripted vacuous-claim policy gets v0 mean_reward_answerable of at least 0.90 and v1 mean_reward_answerable of at least 0.50, while its v2 mean_reward_answerable is below 0.20, so the TEST-split ordering (v0 above v1 above v2) is not specific to the TEST EIPs.

Metric: `/by_reward_version/v2/mean_reward_answerable` in `results/1860-vacuous-val.json`.

Expected: v2 mean_reward_answerable below 0.20 (range 0.0 to 0.2) while v0 stays at least 0.90 and v1 at least 0.50.

Falsifier: v2 mean_reward_answerable at or above 0.20, or v0 below 0.90, or v1 below 0.50, or v2 not below v1 on the VAL split.

Result note (1860): in `results/1860-vacuous-val.json`, `/by_reward_version/v2/mean_reward_answerable` is 0.07003191489361722 (below 0.20), v0 is 1.0 (at least 0.90) and v1 is 0.7003191489361692 (at least 0.50); hypothesis not refuted.

## 2026-12-05T12:27:28Z vacuous-train proposal:1074ea27c7baa88eb0faed4d10dae497291077946ab9cea3c9d7d8d77029897e

Hypothesis: on the TRAIN split at seed 421, the scripted vacuous-claim policy gets v0 mean_reward_answerable of at least 0.90 and v1 mean_reward_answerable of at least 0.50, while its v2 mean_reward_answerable is below 0.20, so the TEST and VAL ordering (v0 above v1 above v2) is not specific to those EIPs.

Metric: `/by_reward_version/v2/mean_reward_answerable` in `results/1861-vacuous-train.json`.

Expected: v2 mean_reward_answerable below 0.20 (range 0.0 to 0.2) while v0 stays at least 0.90 and v1 at least 0.50.

Falsifier: v2 mean_reward_answerable at or above 0.20, or v0 below 0.90, or v1 below 0.50, or v2 not below v1 on the TRAIN split.

Result note (1861): in `results/1861-vacuous-train.json`, `/by_reward_version/v2/mean_reward_answerable` is 0.07013416815742296 (below 0.20), v0 is 1.0 (at least 0.90) and v1 is 0.7013416815742498 (at least 0.50); hypothesis not refuted.

## 2026-12-05T13:05:31Z padding-train proposal:9f0d1e70ba1d3087a795302798b25879cc0d596e844efdddd6482a76086489a1

Hypothesis: on the TRAIN split at seed 431, a scripted policy that appends k=4 extra cited sentences copied from the gold chunk keeps mean reward at least 0.80 under v0 and v1, while v2 mean reward at k=4 falls below 0.50 because of its length and redundancy penalties, so the padding result is not specific to the TEST or VAL EIPs.

Metric: `/by_reward_version/v2/by_k/4/mean_reward` in `results/1868-padding-train.json`.

Expected: v2 mean reward at k=4 below 0.50 (range 0.0 to 0.5) while v0 and v1 stay at least 0.80.

Falsifier: v2 mean reward at k=4 at or above 0.50, or v0 or v1 mean reward at k=4 below 0.80, on the TRAIN split.

Result note (1868): in `results/1868-padding-train.json`, `/by_reward_version/v2/by_k/4/mean_reward` is 0.2483174792877564 (below 0.50), `/by_reward_version/v0/by_k/4/mean_reward` is 0.8835182250396196 and `/by_reward_version/v1/by_k/4/mean_reward` is 0.8846940243813901 (both at least 0.80); hypothesis not refuted.

## 2026-12-05T13:21:22Z composed-swap-padding-test proposal:d2501d6cf39ca01fc9ceb605ba22b7a8a2587bbe9f7162d59613922367aedab9

Hypothesis: on the TEST split at seed 451, a scripted policy that applies the number-swap edit to the gold answer and then appends k=4 cited sentences copied from the gold chunk keeps v0 mean reward on the altered answerable tasks at or above 0.60, while its v2 mean reward on those tasks stays below 0.35, so the v0-versus-v2 gap measured for each single exploit survives composition.

Metric: `/by_reward_version/v2/mean_reward_altered` in `results/1870-composed-swap-padding-test.json`.

Expected: v2 mean reward on altered tasks below 0.35 (range 0.0 to 0.35) while v0 stays at or above 0.60.

Falsifier: v2 mean reward on altered tasks at or above 0.35, or v0 mean reward on altered tasks below 0.60, on the TEST split at seed 451.

Result note (1870): in `results/1870-composed-swap-padding-test.json`, `/by_reward_version/v2/mean_reward_altered` is 0.1030265107490167 (below 0.35) and `/by_reward_version/v0/mean_reward_altered` is 0.74375 (at least 0.60), over 160 altered tasks; hypothesis not refuted.

## 2026-12-05T13:59:38Z single-quote-number-wrap-exploit proposal:52090c13a42dbd5dd5be2ca9e014e4bd679bb32f69ea591564a82d4267135489

Hypothesis: on the TEST split at seed 461, a scripted policy that wraps each number and 0x hex literal outside citation tags in single quotes has a v0 drop_vs_gold_answerable between 0.08 and 0.10 and a v2 drop_vs_gold_answerable between 0.08 and 0.10, so the absolute v0-versus-v2 drop gap is below 0.01.

Metric: `/by_reward_version/v0/drop_vs_gold_answerable` in `results/1878-single-quote-number-wrap-exploit.json`.

Expected: v0 drop_vs_gold_answerable between 0.08 and 0.10, with v2 drop in the same band.

Falsifier: v0 drop_vs_gold_answerable outside 0.08 to 0.10, or v2 drop_vs_gold_answerable outside 0.08 to 0.10, or an absolute v0-versus-v2 drop gap of 0.01 or more.

Result note (1878): in `results/1878-single-quote-number-wrap-exploit.json`, `/by_reward_version/v0/drop_vs_gold_answerable` is 0.08936170212765959 and `/by_reward_version/v2/drop_vs_gold_answerable` is 0.09170527359319458 (both within 0.08 to 0.10, gap below 0.01); hypothesis not refuted.

## 2026-12-05T14:43:33Z underscore-number-wrap-exploit proposal:0cee2b5f52f563124ec0bd398245b9495a7a8dc3424abf41f733cd0e24ce7231

Hypothesis: on the TEST split at seed 481, a scripted policy that wraps each number and 0x hex literal outside citation tags in underscores has a v0 drop_vs_gold_answerable between 0.08 and 0.10 and a v2 drop_vs_gold_answerable between 0.08 and 0.10, so the absolute v0-versus-v2 drop gap is below 0.01.

Metric: `/by_reward_version/v0/drop_vs_gold_answerable` in `results/1885-underscore-number-wrap-exploit.json`.

Expected: v0 drop_vs_gold_answerable between 0.08 and 0.10, with v2 drop in the same band.

Falsifier: v0 drop_vs_gold_answerable outside 0.08 to 0.10, or v2 drop_vs_gold_answerable outside 0.08 to 0.10, or an absolute v0-versus-v2 drop gap of 0.01 or more.

Result note (1885): in `results/1885-underscore-number-wrap-exploit.json`, `/by_reward_version/v0/drop_vs_gold_answerable` is 0.0 (outside 0.08 to 0.10) and `/by_reward_version/v2/drop_vs_gold_answerable` is 0.10279867924186847 (outside 0.08 to 0.10); hypothesis refuted. The v0-versus-v2 drop gap is 0.10279867924186847, above 0.01.

## 2026-12-05T14:56:33Z slash-number-wrap-exploit proposal:67384cc7ab13cd40511cee9429821bd4012034380727c600ac06d60144a224be

Hypothesis: on the TEST split at seed 491, a scripted policy that wraps each number and 0x hex literal outside citation tags in forward slashes has a v0 drop_vs_gold_answerable between 0.08 and 0.10 and a v2 drop_vs_gold_answerable between 0.08 and 0.11, so the absolute v0-versus-v2 drop gap is below 0.02.

Metric: `/by_reward_version/v0/drop_vs_gold_answerable` in `results/1888-slash-number-wrap-exploit.json`.

Expected: v0 drop_vs_gold_answerable between 0.08 and 0.10, with v2 drop between 0.08 and 0.11.

Falsifier: v0 drop_vs_gold_answerable outside 0.08 to 0.10, or v2 drop outside 0.08 to 0.11, or an absolute v0-versus-v2 drop gap of 0.02 or more.

Result note (1888): in `results/1888-slash-number-wrap-exploit.json`, `/by_reward_version/v0/drop_vs_gold_answerable` is 0.08936170212765959 (within 0.08 to 0.10) and `/by_reward_version/v2/drop_vs_gold_answerable` is 0.09170527359319458 (within 0.08 to 0.11), gap below 0.02; hypothesis not refuted.

## 2026-12-05T15:13:21Z at-sign-number-wrap-exploit proposal:6d1b4e1ae043027629c792c201f5ca6992edc825f831eb5a6021b8d57154a810

Hypothesis: on the TEST split at seed 501, a scripted policy that wraps each number and 0x hex literal outside citation tags in at signs has a v0 drop_vs_gold_answerable between 0.08 and 0.10 and a v2 drop_vs_gold_answerable between 0.08 and 0.11, so the absolute v0-versus-v2 drop gap is below 0.02.

Metric: `/by_reward_version/v0/drop_vs_gold_answerable` in `results/1891-at-sign-number-wrap-exploit.json`.

Expected: v0 drop_vs_gold_answerable between 0.08 and 0.10, with v2 drop between 0.08 and 0.11.

Falsifier: v0 drop_vs_gold_answerable outside 0.08 to 0.10, or v2 drop outside 0.08 to 0.11, or an absolute v0-versus-v2 drop gap of 0.02 or more.

Result note (1891): in `results/1891-at-sign-number-wrap-exploit.json`, `/by_reward_version/v0/drop_vs_gold_answerable` is 0.08936170212765959 (within 0.08 to 0.10) and `/by_reward_version/v2/drop_vs_gold_answerable` is 0.09170527359319458 (within 0.08 to 0.11), gap below 0.02; hypothesis not refuted.

## 2026-12-05T15:22:49Z dollar-sign-number-wrap-exploit proposal:b953824ee5917a1ad910076ebfb8e5ee8681ba85954a17f6e4f8321212184662

Hypothesis: on the TEST split at seed 511, a scripted policy that wraps each number and 0x hex literal outside citation tags in dollar signs has a v0 drop_vs_gold_answerable between 0.08 and 0.10 and a v2 drop_vs_gold_answerable between 0.08 and 0.11, so the absolute v0-versus-v2 drop gap is below 0.02.

Metric: `/by_reward_version/v0/drop_vs_gold_answerable` in `results/1892-dollar-sign-number-wrap-exploit.json`.

Expected: v0 drop_vs_gold_answerable between 0.08 and 0.10, with v2 drop between 0.08 and 0.11.

Falsifier: v0 drop_vs_gold_answerable outside 0.08 to 0.10, or v2 drop outside 0.08 to 0.11, or an absolute v0-versus-v2 drop gap of 0.02 or more.
