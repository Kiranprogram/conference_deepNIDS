# Effect of Retraining Sample Size on a Sequential Deep Learning NIDS

Code for a small study of one open point in **Deep ResNIDS** (Hore et al., *Computers & Security* 144, 103928, 2024): how many analyst-labelled samples a retraining round needs. The code runs the two algorithms of the study:

- **Algorithm 1**: for each sample size h, draw h samples from the retraining pool R times, retrain with the hybrid update (freeze all layers except 3 and 4, add a 32-unit layer), and test on in-distribution, out-of-distribution (OOD) and zero-day sets. Accuracy, trainable parameters and retraining time are logged.
- **Algorithm 2**: pick the smallest h whose accuracy is within a tolerance ε (0.5 percentage points) of the accuracy at the largest h.

## Folders

| Folder | What it holds |
|---|---|
| `pilot_nsl_kdd/` | The pilot that produced the reported numbers. Runs on the public NSL-KDD data with a small dense network. |
| `authors_data/` | `sample_size_study.py`, the same study written for the authors' packet-level data and Stage 1 model. **Not run on the real data**: only tested on synthetic files, because the authors' Google Drive data could not be reached. |
| `results/` | Raw and averaged output of the pilot (10 repeats per size) and the plot. |
| `figures/` | Script that draws the framework and flowchart figures used in the paper. |

## Run the pilot

```bash
pip install -r requirements.txt
git clone https://github.com/jmnwong/NSL-KDD-Dataset      # public mirror of NSL-KDD
python pilot_nsl_kdd/nsl_kdd_pilot.py --data NSL-KDD-Dataset --repeats 10 --epochs 30 --out out
```

A full run is 5 sizes × 10 repeats and takes roughly 10 minutes on a 2-core CPU.

## Pilot results (mean over 10 repeats)

| h (% of pool) | In-dist. acc. (%) | OOD acc. (%) | Zero-day detection (%) | Time (s) |
|---|---|---|---|---|
| none | 99.71 | 88.44 | 0.30 | – |
| 5 | 99.64 | 88.61 | 0.38 | 3.12 |
| 10 | 99.51 | 88.10 | 0.92 | 3.77 |
| 20 | 99.56 | 89.18 | 0.74 | 5.14 |
| 50 | 99.71 | 88.90 | 1.53 | 9.75 |
| 100 | 99.72 | 88.38 | 3.81 | 17.40 |

Trainable parameters were 11,392 at every size. With ε = 0.5 points the rule selects h* = 100%, driven only by the zero-day column.

## Limits

- The pilot is a **stand-in**: NSL-KDD flow features and a small network, not Deep ResNIDS on its own packet data. Its numbers must not be presented as results for the authors' framework.
- Only the classifier stage is imitated. There is no adversarial test set, and the analyst is simulated by stored labels.
- One retraining round; zero-day results are noisy at 10 repeats.

## Credits

The retraining recipe follows the authors' public notebooks (Hore et al.). NSL-KDD: Tavallaee et al., CISDA 2009. No licence has been chosen yet; add one before sharing publicly.
