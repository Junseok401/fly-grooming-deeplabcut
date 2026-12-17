# Drosophila grooming analysis with DeepLabCut

Analysis code for Part I-2 of the NP5102 final report (Experimental
Neuroanatomy and Neurophysiology). A single fly in a glass tube was tracked
with DeepLabCut and head-directed foreleg grooming was quantified from the
resulting pose estimates.

## Contents

| Path | What it is |
| --- | --- |
| `submit/groom_velocity.py` | The analysis. Reads a DeepLabCut CSV/H5 and writes bouts, figures and a summary. |
| `submit/make_report_figure.py` | Builds the composite figure used in the report. |
| `submit/dlc_workflow_colab.ipynb` | The Colab notebook used to train and run DeepLabCut. |
| `submit/data/grooming_src_tracking.csv` | DeepLabCut output for the analysed clip. |
| `submit/results/` | Output of the run reported in the assignment. |
| `config.yaml` | DeepLabCut project configuration (body parts, p-cutoff, train fraction). |
| `videos/grooming_src.mp4` | The source recording. |
| `grooming_src...filtered_p30_labeled.mp4` | The same recording with the tracked points drawn on. |
| `grooming_src...best-80.csv` | Raw (unfiltered) DeepLabCut output. |

## The recording

16.07 s, 482 frames, 30 fps, 960 x 720 px, one fly.

## Tracking

Five body parts: `head`, `foreleg_L`, `foreleg_R`, `thorax`, `abdomen_tip`.
99 frames extracted with k-means and labelled by hand, split 95/5 into 94
training and 5 test frames, ResNet-50 backbone with ImageNet weights, 200
epochs on a Tesla T4. DeepLabCut selected the epoch-80 snapshot.

| | px | % of the 69.1 px body length |
| --- | --- | --- |
| train error | 2.20 | 3.2 |
| train error, p-cutoff 0.6 | 1.95 | 2.8 |
| test error | 4.19 | 6.1 |
| test error, p-cutoff 0.6 | 3.54 | 5.1 |

Test mAP 98.02. The test error comes from five frames, so it is a rough upper
bound rather than a precise estimate of generalisation.

Fraction of frames below the 0.60 likelihood cutoff: 0% for head, thorax and
abdomen tip, 14.3% for the left foreleg, 7.9% for the right. The tarsi are
occluded by the head during exactly the behaviour being measured, so that
missingness is correlated with the behaviour rather than random.

## Readout

The first readout was the normalised head-to-foreleg distance, with grooming
defined as a distance below 0.30 body lengths. It detected nothing: the
distance distribution is unimodal, and at the best possible threshold the
false-alarm rate was 75%. The tarsus is the point that touches the head and
also the point most often hidden behind it, so the network places it
confidently at a plausible but wrong position during contact. A confidently
wrong position never trips a distance threshold, so no offset or threshold
adjustment fixes this.

The analysis therefore uses foreleg *movement* instead. Each frame is rotated
into a body-centred frame (origin at the thorax, +x towards the head), so the
fly's own translation and turning do not appear as leg movement. A frame counts
as grooming when foreleg speed exceeds a threshold **and** locomotion is below
its own threshold, so that walking is not scored as grooming.

Thresholds are set from the data, not tuned against the manual score:

* speed: median + 1.5 x MAD of the recording = 4.75 body lengths / s
* locomotion: 80th percentile of the locomotion trace = 1.10 body lengths / s
* bouts separated by <= 0.15 s are merged; bouts shorter than 0.20 s are dropped

Only the left foreleg carries usable signal. The right foreleg prediction sits
in empty background anterior to the head throughout the clip and is excluded.

## Result

Grooming is hierarchical, so the number of events depends on the grain at which
they are merged and filtered. The analysis reports two levels.

At the **episode grain** (merge 2.0 s, minimum 3.0 s, approximating the >3 s bout
criterion of Qiao et al.) the clip contains **one grooming episode, 0.63-8.83 s,
lasting 8.20 s** and occupying 51% of the recording.

At the **sweep grain** (merge 0.15 s, minimum 0.20 s) that episode resolves into
**seven discrete foreleg sweeps**, median duration 0.43 s (IQR 0.35-0.50 s, range
0.30-0.70 s), mean onset-to-onset interval 1.31 s, repetition rate about 0.76 Hz,
duty cycle 38%.

| merge gap / min duration | events | median duration | % of clip |
| --- | --- | --- | --- |
| 0.15 / 0.20 s (sweep) | 7 | 0.43 s | 19.5 |
| 0.5 / 0.5 s | 3 | 1.87 s | 32.4 |
| 1.0 / 1.0 s | 2 | 2.15 s | 26.8 |
| 2.0 / 3.0 s (episode) | 1 | 8.20 s | 51.0 |

These are different levels of one behaviour, not competing estimates of one
quantity. Qiao et al. (2018) report mean grooming event durations around 14 s,
which is the same order as the 8.20 s episode here; the 0.43 s median is an
order of magnitude shorter because it measures sweeps rather than episodes.

The 51% figure is not comparable to the ~13% of waking time those authors report
for iso31+ flies: that comes from multi-day continuous recording, while this is a
short excerpt selected because it contains grooming.

Scoring the clip by eye gave grooming at roughly 3-8 s. The detected episode
contains that window and extends slightly beyond it at both ends.

Only the left foreleg carries usable signal; the right foreleg prediction sits
in empty background throughout and is excluded.

## Running it

```bash
pip install numpy pandas matplotlib
python submit/groom_velocity.py submit/data/grooming_src_tracking.csv --fps 30 --outdir results
```

Optional arguments:

```
--k-mad 1.5        speed threshold = median + k x MAD        (default 1.5)
--merge-gap 0.15   merge events separated by less than this  (default 0.15 s)
--min-bout 0.20    discard events shorter than this          (default 0.20 s)
--manual 3 8       a manually scored window, for validation only
```

To score at the episode grain instead:

```bash
python groom_velocity.py <tracking.csv> --fps 30 --merge-gap 2.0 --min-bout 3.0
```

The script writes `bouts.csv`, `summary.json`, `threshold_sensitivity.csv`,
`grain_dependence.csv` and two figures into the output directory. The composite
figure used in the report is produced by `make_report_figure.py`.

## Reproducing the DeepLabCut steps

Open `submit/dlc_workflow_colab.ipynb` in Google Colab with a GPU runtime, or
run the equivalent calls locally:

```python
import deeplabcut as dlc
cfg = "config.yaml"
dlc.extract_frames(cfg, mode="automatic", algo="kmeans")
dlc.label_frames(cfg)
dlc.create_training_dataset(cfg)
dlc.train_network(cfg, shuffle=1, batch_size=8, epochs=200, save_epochs=25)
dlc.evaluate_network(cfg, Shuffles=[1], plotting=True)
dlc.analyze_videos(cfg, ["videos/grooming_src.mp4"], shuffle=1, save_as_csv=True)
dlc.filterpredictions(cfg, ["videos/grooming_src.mp4"], shuffle=1,
                      filtertype="median", windowlength=5, save_as_csv=True)
dlc.create_labeled_video(cfg, ["videos/grooming_src.mp4"], shuffle=1, filtered=True)
```

DeepLabCut 3.0.3 requires Python 3.10 or later. The GUI extra installs
`napari-deeplabcut`, which uses PySide6 rather than PyQt5.
