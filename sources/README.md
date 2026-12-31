# Sources and scope

The [Vesuvius Challenge](https://scrollprize.org/data) and its imaging, surface, model and annotation contributors provided the underlying scans, flattened surface geometry, ink predictions and labels. Consult the [data browser](https://scrollprize.org/data_browser) and the terms for each source before using or redistributing assets. This repository conveys no rights to underlying third-party material.

| Views | Prediction and reference |
|---|---|
| PHerc. 841 | Fine predictions registered to the coarser analysis grid. [ag896](ag896-register.json), [ag405](ag405-register.json), [w00](w00-register.json) |
| PHerc. 9B | [Fine prediction and registration](nine-register.json) |
| PHerc. 500P2 and 814 | [Prediction and label identifiers](500-814.json). Four-by-four pooling followed by rounding to byte levels. |
| PHerc. 343P | Previously registered, percentile-scaled team 2.2 µm model map on an opened fragment. The comparison uses infrared photograph traces. |

The two optional context fits in the reader were trained on sampled sites from 9B, 841, 500P2 and 814. They are experimental. The Bounded rule uses the input map and neighbourhood scores without those fits. The demonstration creates a synthetic map for each of the three input roles. Upstream scans, prediction maps, review crops, human responses, label packs and third-party model weights are excluded.
