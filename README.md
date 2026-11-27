# CardioSignature Review

**A budgeted ECG review queue evaluated on an independent cohort.** Scores help prioritize candidate heartbeats in retrospective research.

## Open the demo

Open `index.html` directly in a browser. No account, installation, network access, or original ECG files are needed. Select a scoring model and review budget, then compare three queue policies. The candidate waveform panel shows automatically detected, resampled examples from the external cohort. The release demo video shows the same interface working.

## Evaluation

The candidate uses training-time ECG artifact augmentation, a 20 Hz low-pass filter on resampled windows, waveform statistics, RR intervals and a gradient-boosted classifier. Beat locations at evaluation time come from WFDB XQRS on native-rate lead II. Model development used MIT-BIH only. All 75 INCART records from 32 patient groups were used for the external evaluation without fitting to INCART.

The primary endpoint was end-to-end PVC recall at a fixed 10% total review budget. Review slots are rounded up per recording to set the total, then the same count is used for all policies. All eligible detector outputs can consume a slot and every annotated PVC is in the denominator. Matching is one-to-one and within 100 ms, rounded to the nearest sample. Unmatched or out-of-window PVCs count as misses. Tied scores are ordered by record identifier, then sample.

| Method | Queue | PVCs recovered | Recall | Recordings with a slot |
| --- | --- | ---: | ---: | ---: |
| Original statistics | Per-record | 8,521 / 20,013 | 42.6% | 75 / 75 |
| Original statistics | Minimum coverage + shared | 11,673 / 20,013 | 58.3% | 75 / 75 |
| RR only | Minimum coverage + shared | 11,772 / 20,013 | 58.8% | 75 / 75 |
| Robust statistics + RR | Per-record | 9,136 / 20,013 | 45.7% | 75 / 75 |
| **Robust statistics + RR** | **Minimum coverage + shared** | **13,844 / 20,013** | **69.2%** | **75 / 75** |
| Robust statistics + RR | Shared | 15,833 / 20,013 | 79.1% | 71 / 75 |
| Robust statistics + RR + Signature L3 | Minimum coverage + shared | 13,694 / 20,013 | 68.4% | 75 / 75 |

Every row reviews 17,434 candidates. The primary paired comparison with RR only at the same budget and policy is +10.4 percentage points (95% patient-cluster bootstrap interval −6.0 to +24.3 points). Against original statistics using the same policy, the gain is +10.8 points (95% interval +2.4 to +22.0 points). The bootstrap resamples patient-level counts from the already allocated queues. It describes uncertainty conditional on the observed allocation.

The minimum-coverage policy first reserves half the chosen fraction per recording, then assigns the remaining slots to the highest scores across the cohort. At a 10% budget, this reserves 5% per recording. The original statistics model using a fully shared queue recovered 13,850 PVCs and allocated slots to 69 recordings. The default policy favors minimum coverage, with higher total recall available through the shared policy.

## Run and reproduce

Python 3.13.7 and the pinned dependencies below match the Windows evaluation. Install in a virtual environment. The data downloader uses PhysioNet and its public AWS mirror. The three datasets together require roughly 1 GB of disk space. Evaluation uses CPU only.

```sh
python -m pip install -r requirements-verified.txt
python -m unittest -v
python download_data.py mitdb data/mitdb
python download_data.py nstdb data/nstdb
python download_data.py incartdb data/incartdb
python evaluate_external.py --mit data/mitdb --noise data/nstdb --incart data/incartdb --output results --workers 4
python summarize.py --incart data/incartdb
python build_demo.py
```

To rerun the separate development experiment with recorded artifact snippets, use:

```sh
python development.py --project . --ecg data/mitdb --noise data/nstdb --output results/development_validation.csv
```

`results/external_metrics.csv` contains all 36 model, budget and queue settings. `external_by_record.csv` contains per-record counts. `external_audit.csv` accounts for reference beats, eligible detections and matches. `external_scores.csv.gz` preserves predictions and matches for audit. `paired_comparisons.json` stores paired effects and intervals. `demo_data.json` supplies the offline demo. The external test uses lead II at its native 257 Hz sampling rate and includes 173,985 eligible detections.

## Attribution

- MIT-BIH Arrhythmia Database v1.0.0, George Moody and Roger Mark. [Dataset and license](https://doi.org/10.13026/C2F305).
- MIT-BIH Noise Stress Test Database v1.0.0, George Moody and Roger Mark. [Dataset, license and original experiment](https://doi.org/10.13026/C2HS3T).
- St Petersburg INCART 12-lead Arrhythmia Database v1.0.0, St Petersburg Institute of Cardiological Technics, distributed by PhysioNet. The demo includes derived beat snippets. [Dataset and Open Data Commons Attribution license](https://doi.org/10.13026/C2V88N).
- Automatic beat detection uses the Python WFDB [XQRS implementation](https://wfdb.readthedocs.io/en/latest/processing.html). Classification and scaling use [scikit-learn](https://scikit-learn.org/); filtering and analysis use [SciPy](https://scipy.org/), [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/), and [Matplotlib](https://matplotlib.org/). Path signature background: [Lyons, 1998](https://doi.org/10.4171/RMI/240). RR feature background: [de Chazal et al., 2004](https://doi.org/10.1109/TBME.2004.827359). The classifiers were trained for this project without pretrained weights.
- AI disclosure: OpenAI ChatGPT assisted with experimental design, implementation, tests, analysis, interface and writing. Demo narration was synthesized with Microsoft Windows Speech. Screen capture and encoding used Playwright and FFmpeg.

## Scope

This is a retrospective research tool for comparing review policies. It focuses on the reference V label. The offline RR representation uses the next detected beat and is available after that beat arrives. The cohort consists of selected Holter recordings from one external database. Staff time, calibration, clinical benefit, and safety under real workflow use remain unmeasured. See [the submission description](SUBMISSION.md) for risks and follow-up.
