# Strata · Scroll Reader

Compare an existing ink prediction with a conservative, direction-aware view of the same patch. Strata keeps the input visible so a reader can check whether a filter strengthens a faint mark or fills the gap between strokes. It works on flattened surface predictions. It does not decode raw CT volumes or generate transcriptions.

**Reader 1.4** · [Seven-view results](fir_review/RESULTS.md) · [Source credits](sources/README.md)

## Open the reader

Download the repository ZIP, extract it and open **[Strata.html](Strata.html)** in a browser. No setup or server is needed. Choose **Open map** for a greyscale PNG or a 2D uint8 NumPy prediction. Dragging a file onto the page also works. The built-in example is synthetic.

Choose **Show changes** to check which faint marks enter and leave a fixed review area. Teal marks increases and amber marks decreases. Select a point for paired scores or press **Next change** to zoom to a disagreement. This alternates entering and leaving examples where possible. The queue is computed without labels. The two images share zoom and brightness settings. **Save comparison** exports a labelled image. All processing happens on your device.

For full-size tiled TIFFs, Zarr arrays and optional registration use the Python workflow below. The standalone page accepts compact maps up to 4 million pixels, processes a window of up to 512 pixels per side and assumes the input is already on the analysis grid. Run `python3 verify_viewer.py` with Node.js installed to check the browser implementation against Python.

## Find possible ink

Choose **Show changes → Possible ink → Next candidate**. Switching to Possible ink jumps to the first suggestion if there is one. Use **Compare** to examine the mark at the same zoom. Look for a stroke continuing through the point, a gap between strokes or a nearby fibre. Switch back to **All changes** to see both gains and losses.

The queue looks for increased selection weight near existing marks. It multiplies the increase by the mean original selection weight in a 25 × 25 neighbourhood, excluding the point itself and clipping to the window. It keeps the highest product in each 32 × 32 cell. The maps and thresholds stay fixed. An isolated stroke may have little support. A surrounded gap can have too much.

### Does the order help?

At a 20% review area we compared the first ten additions in each order, or all additions when fewer were available. We used 150 non-overlapping 256 × 256 windows outside the example regions on five previously studied manuscripts. Both orders used the same 1,443 suggestions by count. The worker calculated the queues before looking up annotations.

| Order | Labelled ink | Labelled blank | Unlabelled | Ink share among labelled points |
|---|---:|---:|---:|---:|
| All changes, additions only | 466 | 573 | 304 | 44.85% |
| Possible ink | 487 | 557 | 299 | 46.65% |

This found 21 more labelled ink points in the same review budget. Ink counts rose in 27 windows, fell in 18 and tied in 105. On PHerc. 500P2 both ink and blank counts increased. Unknown points were excluded only from the percentages. This is a development comparison of a search order. The underlying recall is unchanged.

The six original windows informed the choice to focus on additions. There the first ten additions per window yielded 37 versus 45 labelled ink points. At twenty they yielded 78 versus 80, with more labelled blanks in the new order. Reordering both gains and losses hurt the first ten mixed suggestions, so All changes remains the default.

For the additional comparison we took all complete, grid-aligned groups of four 128 × 128 evaluation tiles outside the example windows. Only tiles in the labelled evaluation packs can contribute. The 64-pixel input halos can overlap. To replay on separately held 1.4 packs, run `python3 focus_replay.py /path/to/packs` with NumPy 2 and Node.js. It uses the browser queue code. The tests in `verify_viewer.py` also check the queue against direct neighbourhood counts and verify the score maps stay unchanged.

## Try a real scroll

With Python 3.11+, NumPy 2 and system libtiff, choose a reference field below. The following command retrieves one public prediction from the Vesuvius Challenge, verifies its source and two output checksums, then builds a local comparison. PHerc. 814 is approximately 9 MB. Review the [data terms](https://scrollprize.org/data) before downloading. The temporary TIFF is discarded when the command exits.

```sh
python3 real_example.py 814 scroll-814.html --download
```

Open `scroll-814.html`, choose **Next change** and switch between **Compare** and **Show changes** at the same location. For an existing official file, use `--local path/to/814.tif` in place of `--download`. The six [recorded inputs](sources/examples.json) cover PHerc. 814 (`814`), 841 (`ag896`, `ag405`, `w00`), 500P2 (`500`) and 9B (`nine`). All fields are 512-pixel squares previously selected by greatest annotation coverage. The viewer uses all window pixels. Full-field research metrics use labelled sites only.

## Which view should I trust?

Keep the original in view. A higher score can help locate faint ink while hiding the break between two strokes. In the browser, choose **Next change** and inspect the same point on both sides. Treat a line visible only after filtering as a question to investigate. The Python tools also offer a stronger filter called Along strokes.

| View | Mean recall at 0.5% false positives | Recall using whole score levels | Complete short ink runs | Gaps filled / gaps with both flanks visible |
|---|---:|---:|---:|---:|
| Input | 33.32% | 32.43% | 80 | 238 / 239 |
| Bounded | 35.65% | 35.19% | 79 | 246 / 249 |
| Along strokes | 36.82% | 36.82% | 72 | 272 / 273 |

These are development results on 9,879,963 labelled sites. Each of five manuscripts has the same weight in mean recall. We average the three related PHerc. 841 views first. The first column splits ties at the cutoff to meet the false-positive budget on labelled blanks. The second includes only entire score levels within budget.

The two counts on the right use a **separate** test. Select the highest-scoring fifth of labelled sites in each view and pool the short runs. Of 297 ink runs, Bounded preserved seven more complete runs than Along strokes and one fewer than the input. Of 528 gaps, different numbers have both flanks selected under each method. Nearly every such gap was filled. None of these counts measures letters read.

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

The replay verifies pack digests, six scoring layers, area budgets and full spans across tile boundaries. Individual review targets and human answers are excluded. The repository contains aggregate results, code and a synthetic example. Keep source maps, study files and private application material outside this directory. No publication licence has been applied.
