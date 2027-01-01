# Strata · Inspect faint ink

**Find a faint mark, check it against the original and save both views.** Strata is an offline reader for flattened ink predictions. It points to places where a small change in the score could alter what a reader sees. Both views follow the same point, zoom and brightness scale.

1. Download the ZIP using **Code → Download ZIP**. Extract it and open **[Strata.html](Strata.html)** in your browser. The simulated demo starts immediately. No installation or server is needed.
2. Choose **Show changes → Possible ink**. The reader jumps to a candidate near an existing mark. Choose **Compare** to check whether it looks like a stroke, a gap or a fibre in the original.
3. Select **Next candidate** in Show changes to move on. Use **Save comparison** to keep a labelled image, or **Open map** to try your own greyscale PNG or 2D uint8 NumPy prediction. Files stay on your device.

![The same simulated strokes before and after filtering, with a third panel highlighting changes in the top fifth](strata-demo.png)

*Simulated strokes from the offline demo.* The original and filtered images look similar because Strata limits changes to four brightness levels. In the third panel teal marks increases in selection weight, amber marks decreases and white marks retained selection.

[Try a real scroll](#try-a-real-scroll) · [Generate eight before-and-after panels](#compare-five-readers-on-the-same-crops) · [Full seven-view results](fir_review/RESULTS.md) · [Credits](sources/README.md)

## What changed on real material?

Across seven previously studied views of five manuscripts, the filter increased mean ink recall from **33.32% to 35.65%** at a 0.5% false-positive rate on labelled blanks. Each manuscript has equal weight. The three views of PHerc. 841 informed filter selection. On one of them, w00, recall fell.

![Ink recall before and after filtering for every individual view, including the decrease on w00](strata-transfer.svg)

**Why keep the input visible?** Narrow gaps were already hard to see in the input. At a separate top-fifth review budget, the input filled 238 of 239 labelled gaps with both flanks visible. The filtered view filled 246 of 249. The sets of visible gaps differ, so subtracting these counts cannot tell us how many gaps the filter closed. The replay checks both sides and every point between them. It cannot establish whether a mark is a letter.

Strata is the tool. **Bounded** is the name of its filter in the viewer and tables. The other filters below are comparisons. The browser needs only the HTML file. Use the Python tools to reproduce measurements, inspect tiled TIFF or Zarr maps, or register scans. The browser handles up to 4 million pixels and examines windows up to 512 pixels per side.

## Find possible ink

Choose **Show changes → Possible ink → Next candidate**. Switching to Possible ink jumps to the first suggestion if there is one. Use **Compare** to examine the mark at the same zoom. Look for a stroke continuing through the point, a gap between strokes or a nearby fibre. Switch back to **All changes** to see both gains and losses.

The queue looks for increased selection weight near existing marks. It multiplies the increase by the mean original selection weight in a 25 × 25 neighbourhood, excluding the point itself and clipping to the window. It keeps the highest product in each 32 × 32 cell. The maps and thresholds stay fixed. An isolated stroke may have little support. A surrounded gap can have too much.

### Does the order help?

At a 20% review area we compared the first ten additions in each order, or all additions when fewer were available. We used 150 non-overlapping 256 × 256 windows outside the example regions on five previously studied manuscripts. We inspected 1,443 points in each order. Both lists were created before looking up annotations.

| Order | Labelled ink | Labelled blank | Unlabelled | Ink share among labelled points |
|---|---:|---:|---:|---:|
| All changes, additions only | 466 | 573 | 304 | 44.85% |
| Possible ink | 487 | 557 | 299 | 46.65% |

Possible ink surfaced 21 more labelled ink points at the same review budget. Ink counts rose in 27 windows, fell in 18 and tied in 105. On PHerc. 500P2 both ink and blank counts increased. Unknown points were excluded only from the percentages. This is a development comparison of a search order. The underlying recall is unchanged.

The six real example windows informed the choice to focus on additions. There the first ten additions per window yielded 37 versus 45 labelled ink points. At twenty they yielded 78 versus 80, with more labelled blanks in the new order. Reordering both gains and losses hurt the first ten mixed suggestions, so All changes remains the default.

For the additional comparison we took all complete, grid-aligned groups of four 128 × 128 evaluation tiles outside the example windows. Only tiles in the labelled evaluation packs can contribute. The 64-pixel input halos can overlap. To replay on separately held 1.4 packs, run `python3 focus_replay.py /path/to/packs` with NumPy 2 and Node.js. It uses the browser queue code. The tests in `verify_viewer.py` also check the queue against direct neighbourhood counts and verify the score maps stay unchanged.

## Try a real scroll

With Python 3.11+, NumPy 2 and system libtiff, choose a reference field below. The following command retrieves one public prediction from the Vesuvius Challenge, verifies its source and two output checksums, then builds a local comparison. PHerc. 814 is approximately 9 MB. Review the [data terms](https://scrollprize.org/data) before downloading. The temporary TIFF is discarded when the command exits.

```sh
python3 real_example.py 814 scroll-814.html --download
```

Open `scroll-814.html`, choose **Next change** and switch between **Compare** and **Show changes** at the same location. For an existing official file, use `--local path/to/814.tif` in place of `--download`. The six [recorded inputs](sources/examples.json) cover PHerc. 814 (`814`), 841 (`ag896`, `ag405`, `w00`), 500P2 (`500`) and 9B (`nine`). All fields are 512-pixel squares previously selected by greatest annotation coverage. The viewer uses all window pixels. Full-field research metrics use labelled sites only.

## Compare five readers on the same crops

Generate a local page of **eight before-and-after comparisons** and a JSON score table. Download [OneSheet Bench Pairs v0.9.0](https://github.com/praysimanjuntak/onesheet/releases/download/v0.9.0/onesheet-bench-pairs.zip) (29 MB) after reviewing the [benchmark and data terms](https://github.com/praysimanjuntak/onesheet/blob/main/docs/ink.md#bench-mini). Leave the ZIP intact. From the Strata directory run the following with Python 3.11+, NumPy 2 and Node.js.

```sh
python3 compare_onesheet.py /path/to/onesheet-bench-pairs.zip local-report
```

Use an unused output directory. Open `local-report/index.html`. The script checks the ZIP digest and the five published average precision values under both inference settings. It uses the supplied maps and Strata's actual browser code. There is no training or model download. All panels stay local.

**How often is blank papyrus called ink at 80% recall?** Lower is better. Each chip uses the first whole score threshold reaching at least 80% of its labelled ink. Average the views of each scroll first, then weight four scrolls equally. Native means the supplied prediction, 8-bit is the rounded input to the viewer and Bounded is the filtered version of that same input.

| OneSheet Mini input | Native | 8-bit | Bounded |
|---|---:|---:|---:|
| Argus V3 · INT8 | 16.46% | 16.76% | 16.29% |
| Reader V3 · INT8 | 19.61% | 20.56% | 20.13% |
| Reader V4 · INT8 | 15.78% | 16.36% | 16.29% |
| Scribble PU · INT8 | 25.46% | 25.73% | 23.52% |
| Ink 9 µm · INT8 | 48.28% | 49.90% | 47.35% |
| Argus V3 + Reader V4 · INT8 | 14.54% | 14.80% | 14.43% |
| Argus V3 + Reader V4 · FP32 | 14.48% | 14.69% | 14.18% |

Averaging the two probability maps before rounding accounts for most of the gain. Relative to the native INT8 mean, the filtered result improved three scrolls and worsened PHerc. 1447 (35.92% to 36.28%). For Reader V4 alone, filtering recovers only some of the cost of rounding to 8-bit. The included script also reports average precision and ROC area. Its error panels compare the two display paths at their own thresholds.

The eight 256 × 256 crops contain 481,354 labelled sites across PHerc. 0306B, 0841, 0846B and 1447. They were selected for mixed labels. Both precisions cover the same sites. We knew the published Mini results when choosing this pair and had previously examined data from 841 and 1447. This is a diagnostic. It does not establish a lead on unseen scrolls. The viewer uses zero padding at the crop edge.

Credit to [OneSheet](https://github.com/praysimanjuntak/onesheet), the Vesuvius Challenge and contributors, ruiconte, Domenico Russo, ScrollPrize and archie-fox. OneSheet distributes the separate benchmark scores and data under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). No maps, model weights or annotations from that archive are included here.

## How much does stronger filtering change?

Keep the original in view. A higher score can help locate faint ink while hiding the break between two strokes. In the browser, choose **Next change** and inspect the same point on both sides. Treat a line visible only after filtering as a question to investigate. The Python tools also offer a stronger filter called Along strokes.

| View | Mean recall at 0.5% false positives | Recall using whole score levels | Complete short ink runs | Gaps filled / gaps with both flanks visible |
|---|---:|---:|---:|---:|
| Input | 33.32% | 32.43% | 80 | 238 / 239 |
| Bounded | 35.65% | 35.19% | 79 | 246 / 249 |
| Along strokes | 36.82% | 36.82% | 72 | 272 / 273 |

These are development results on 9,879,963 labelled sites. Each of five manuscripts has the same weight in mean recall. We average the three related PHerc. 841 views first. The first column splits ties at the cutoff to meet the false-positive budget on labelled blanks. The second includes only entire score levels within budget.

At the separate top-fifth review budget, we pooled 297 short ink runs and 528 gaps. Bounded preserved seven more complete ink runs than Along strokes and one fewer than the input. The denominators in the last column count only gaps with both flanks selected under each method.

Run `python3 compare_results.py` to check the table and individual manuscript results from the included aggregate records. This needs only the Python standard library. See [the detailed comparison](fir_review/RESULTS.md) for uncertainty, selection and counterexamples.

## Python workflow

Use Python 3.11 or later and NumPy 2. Run these commands from the repository root. Choose new output directories each time.

```sh
python3 -m pip install "numpy>=2,<3"
python3 -m fir_reader demo example
python3 -m fir_reader.inspect_map example/maps/argus.npy inspection --factor 1 --origin 64 64 --size 192
python3 -m fir_review inspection comparison
```

Open `comparison/index.html` in a browser. Compare Input map with Bounded, then try Along strokes and Both ends. Click a point to inspect scores. Use the top-fifth view to see where the selected pixels change. The demo generates three synthetic test maps. It contains no manuscript image or research annotation.

## Inspect your own map

Supply a two-dimensional uint8 prediction with high values for stronger ink evidence. NumPy files work directly. Tiled TIFFs require system libtiff and trusted, single-band unsigned 8-bit images with top-left orientation, black zero and tiles up to 1,024 pixels square. For Zarr arrays, install `zarr>=3.1,<4`. Choose a reduction of 1, 2 or 4 to approximate 9 µm per output pixel. Pass row and column on the resulting grid. Window sides are limited to 512 pixels.

```sh
python3 -m fir_reader.inspect_map map.npy region --factor 1 --origin 0 0 --size 512
python3 -m fir_review region region-comparison
```

For a matching fine prediction on a known registered grid, use the relevant [source record](sources/) with `--grids sources/ag896-register.json` in place of the factor. Check source identity and geometry before using any registration. The reader requests context beyond the displayed crop. The CLI processes small tiles and paces its main loop. Imports, individual operations and disk access can still cause short bursts.

The output `bounded.npy` stores unsigned 16-bit scores with 256 units per brightness level. Bounded clips movement toward Along strokes to ±1,024 units. Nearby ranks may change even when the high byte looks identical. These are ranking scores. Always check against the original, especially near narrow gaps.

## Evidence and limits

[See the development comparisons](fir_review/RESULTS.md) across seven previously examined views of five manuscripts. The three PHerc. 841 views informed rule selection. On those views mean recall at a 0.5% false-positive rate on labelled blanks rose from 25.56% to 28.99%. Recall fell on w00, and Bounded still filled 136 of 138 short 841 gaps with both flanks selected. The results establish neither independent reader improvement nor new text.

```sh
python3 -m fir_review.test_review
```

This deterministic check covers score limits, ties, partial tiles, seam crossings and conversion. The optional numerical replay requires separately held Strata 1.4 evaluation packs. Place each local pack alongside its corresponding [check file](rescue/) in a separate directory. For example, with 814.zip and 814-check.json in that directory, run the following command. Omit the tag to check all seven.

```sh
python3 -m fir_review.replay /path/to/packs --tag 814 --cpu .08
```

The replay verifies pack digests, six scoring layers, area budgets and full spans across tile boundaries. Individual review targets and human answers are excluded. To check browser agreement with the Python filter, install Node.js and run `python3 verify_viewer.py`. The reader works from existing maps. Recovery of new text and improvements in human reading remain unverified.
