# Data

Everything the app and its model need. No real recordings: those are our own voices, so only their measurements
are here.

| File | What it is |
|---|---|
| `train_features.npz` | 10,000 synthetic training clips (2,000 per class, "diverse" recipe, seed 0): 38 features each (`X`), the class (`y`) and the speech source (`groups`). |
| `synth_test_features.npz` | 2,000 synthetic test clips made from held-out sources (seed 1000), same format. |
| `real_clips.csv` | The 121 real phone recordings that both listeners labelled the same: labels from each listener, the final label, the device, the 38 features, and the file's path inside the ML project's `data/raw/`. |
| `experiments.json` | Results of the CSCI 6364 experiments (3 models x 2 recipes x 10 seeds): synthetic vs real macro-F1 with bootstrap intervals, Wilcoxon tests, McNemar tests, feature importance. |
| `examples/` | Five synthetic example clips for trying the app (DATS 6401 mid-term data: Mini LibriSpeech speech, CC BY 4.0, with ESC-50 wind and noise, CC BY-NC 3.0, or hum and clipping added by script). |

The synthetic training clips were made from Freesound speech, wind and noise recordings (CC0, CC BY and CC BY-NC;
every source with its licence is listed in the ML project's `data/manifests/sources.csv`).
`python scripts/build_model.py --import-from <ML-Project>` rebuilds these files from the ML project.
