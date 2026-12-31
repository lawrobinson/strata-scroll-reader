# Evaluating Bounded on seven known views

[Candidate selection](evidence/selection.json)

## Selection and results

The earlier Both ends rule looks for support from opposite directions. Strong context can change how a thin line appears and can suppress locally convincing peaks. **Bounded** starts with Along strokes and limits the movement of each input score to four byte levels in either direction. For an input score x and an Along strokes score a, the new score is `x + clip(a − x, −1024, 1024)` in the stored 1/256-level units. Unlike a fixed probability model, this controls score movement rather than the number of decisions changed. Nearby ranks can still switch.

We screened 16 alternatives. Four improved AUROC on all three PHerc. 841 views while losing at most one percentage point of strict recall on any of them. The highest mean recall among these four selected the same rule for all seven views. The machine-readable name is `preserve`. Earlier results on all masks were known. The other four views were not used to select the rule in this screen, but they are not fresh blind tests. The 9,879,963 labelled sites represent five manuscripts, with three related 841 views. No manuscript-level p-value is justified.

Each arrow runs from the input to Bounded. Strict recall allows 0.5% false positives on labelled blanks, with a separate threshold for each view and method. Precision in the top fifth uses the same review area. Intervals are the 2.5th and 97.5th percentiles of the change in strict recall in percentage points over 2,000 paired resamples of 512-pixel blocks. Recompute the cutoff inside every draw. These ranges describe variation within each known region.

| View | AUROC | Strict recall | Top 20% precision | Blocks | 95% range, pp |
|---|---:|---:|---:|---:|---:|
| [841 · ag896](evidence/ag896-audit.json) | .92021 → .92319 | 9.24% → 16.46% | 85.02% → 85.72% | 14 | -1.07 to +14.96 |
| [841 · ag405](evidence/ag405-audit.json) | .86939 → .87128 | 15.93% → 19.64% | 69.70% → 69.91% | 15 | +0.13 to +7.50 |
| [841 · w00](evidence/w00-audit.json) | .97133 → .97301 | 51.49% → 50.88% | 86.60% → 86.70% | 16 | -3.81 to +1.16 |
| [9B](evidence/nine-audit.json) | .95136 → .95423 | 38.90% → 42.06% | 85.78% → 85.84% | 12 | +0.50 to +10.97 |
| [814](evidence/814-audit.json) | .94410 → .94662 | 24.54% → 28.28% | 91.38% → 92.39% | 2 | -5.27 to +10.87 |
| [500P2](evidence/500-audit.json) | .97431 → .97686 | 55.25% → 56.30% | 86.82% → 86.99% | 27 | -0.15 to +1.66 |
| [343P · IR](evidence/ir-audit.json) | .90903 → .93440 | 22.37% → 22.60% | 44.36% → 45.30% | 23 | -0.35 to +1.23 |

Bounded improved AUROC and precision in the top fifth on all seven views, although some differences are small. Strict recall improved on six. Only ag405 and 9B had positive lower limits for strict recall. The two blocks on 814 make its range fragile. Multiple comparisons, prior tuning and possible model exposure to related labels limit any inference.

## Where useful ink is still lost

These are equal means over the three 841 views for the first three columns. The last three columns count axial runs pooled across the same views. The nominal 292 labelled short gaps and 177 short ink runs can overlap or belong to the same letter. A short run spans 2–16 consecutive labels with a labelled flank on either side. Unknown sites interrupt a run.

| Method | AUROC | Strict recall | Top 20% precision | Gap bridges | Ink runs missed entirely | Ink runs selected entirely |
|---|---:|---:|---:|---:|---:|---:|
| Input | .92031 | 25.56% | 80.44% | 131 | 137 | 35 |
| Diffusion | .92379 | 27.32% | 80.75% | 136 | 137 | 33 |
| Sensitive | .92253 | 19.61% | 81.18% | 163 | 146 | 22 |
| Along strokes | .92352 | 27.41% | 81.22% | 154 | 141 | 28 |
| Both ends | .92321 | 26.24% | 81.52% | 180 | 150 | 19 |
| Bounded | .92249 | 28.99% | 80.78% | 136 | 139 | 34 |

**A high midpoint alone cannot demonstrate a closed gap.** We now require both labelled ink flanks and every intervening blank to be selected. Only 138 of 292 gaps had both flanks visible for Bounded. Of those, 136 were bridged. The input had 131 with both flanks visible and all 131 were bridged. Both ends reached both sides of 180 and bridged all 180. Bounded saved only two visible openings. This is still a serious loss of fine shape. These measurements describe one-dimensional runs. They cannot establish letter-level connectivity.

We count fully selected and completely missing ink runs separately. Cases that are partly selected make up the remainder. Counts include crossings of tile seams. For a tied cutoff, the probability of including every required tied site uses sampling without replacement from that score bin. The probability of excluding every tied site uses the complementary count. Tables show expected counts, which need not be integers. For 343P the reference has no eligible fully flanked short runs. Missing evidence is shown as a dash.

## Comparison with the earlier entry

The previous two-scan 3:1 blend averaged .92242 AUROC and 28.99% strict recall on 841. Bounded uses the registered fine prediction alone and averaged .92249 and 28.99%. The difference is negligible. Diffusion has better average AUROC here. On 9B the older equal mix still leads Bounded at .97112 AUROC and 43.89% recall. On 814 the earlier Sensitive filter reached 36.95% recall. On the opened 343P fragment Bounded restored 99.44% precision in the top 1% compared with 91.86% for Along strokes, but Along strokes has higher overall ranking and strict recall. No reported score switches to the best method for each manuscript.
