# CardioSignature Review

**One review budget. More PVCs found. Every recording gets a slot.**

## Problem and who has it

Long ambulatory ECG recordings can generate more candidate beats than a reviewer can inspect immediately. ECG review teams need a way to select which candidates to inspect first, while maintaining some coverage across recordings. CardioSignature Review lets users compare how models and queue policies prioritize premature ventricular contractions (PVCs) under the same review budget.

## Method

The pipeline detects candidate beats automatically from a single ECG lead using WFDB XQRS. It scores each candidate with resampled waveform statistics and RR intervals, using a gradient-boosted classifier trained on MIT-BIH waveforms and augmented with recorded ECG artifacts. The review policy reserves half of the target review fraction per recording, then allocates the remaining slots across all recordings by score. The demo shows the input waveform, queue controls and the resulting review coverage.

## Evaluation

We trained and selected the candidate using MIT-BIH and evaluated it without fitting on **75 independent INCART recordings from 32 patient groups**. We compared the original statistics classifier, an RR-only baseline, the proposed model and a third-order path-signature variant. All methods used identical automatic beat detections and a fixed reviewed-beat count within each budget. Detector outputs were matched one-to-one to reference beats within 100 ms. Review recall uses **all 20,013 reference PVCs** as its denominator, including 392 PVCs that had no eligible matched detection.

At the 10% budget, every method reviewed **17,434 of 173,985 candidates**.

| Model and queue | PVCs recovered | Recall | Recordings with a slot |
| --- | ---: | ---: | ---: |
| Original statistics, 10% in every recording | 8,521 | 42.6% | 75 |
| Original statistics, minimum coverage + shared | 11,673 | 58.3% | 75 |
| RR only, minimum coverage + shared | 11,772 | 58.8% | 75 |
| **Proposed model, minimum coverage + shared** | **13,844** | **69.2%** | **75** |
| Proposed model, fully shared | 15,833 | 79.1% | 71 |

Under the same queue and budget, the proposed model recovered **2,171 more PVCs** than the original statistics classifier, a +10.8 percentage-point gain (paired patient-bootstrap 95% interval +2.4 to +22.0). It recovered **2,072 more PVCs** than RR only, a +10.4 point estimate (95% interval −6.0 to +24.3). The interval includes zero, so superiority over RR alone remains uncertain. The fully shared queue recovered more PVCs while leaving four recordings without a slot. The path-signature variant recovered 13,694 PVCs under the minimum-coverage queue. The repository includes per-record outcomes, all budget settings, grouped uncertainty, audit counts, seeds, and a development noise stress test.

## Who benefits, and who could be harmed

ECG researchers and review teams may use the project to explore review allocation policies. A low-ranked or missed candidate could delay attention if reviewers relied on queue order alone. False detections and other rhythms also consume slots. The interface exposes how many recordings receive review slots and how many annotated PVCs lie outside the queue. The project is a retrospective research prototype.

## Limitations

The external evaluation uses one historical cohort, with 75 recordings from 32 patients, one lead per recording, and the reference V label. The review budget counts beats, rather than measured staff time. Rhythm context depends on the quality of automatic detections and incorporates the next detected beat. The minimum per-record allocation is a design choice. Its clinical utility, effect on review time, probability calibration and performance in other care settings remain unmeasured.

## With another month

We would validate the queue prospectively with ECG reviewers, measure review time and missed events, and test additional recording devices and care settings. We would evaluate a low-signal-quality fallback and report whether the same budget provides acceptable coverage across patient groups.

## Attribution

See the repository README for data licenses, algorithm and software credits, third-party libraries, and AI use disclosure. The interface demonstrates derived ECG snippets from the public INCART dataset.
