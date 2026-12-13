# Model card: LVH-ECG (millivolt-input residual network)

## Model details

- **Developers:** Ali Mirza, Oluwakorede Akele, Juyong Lee (University of Connecticut). Version 1.0.0; December 2026.
- **Type:** one-dimensional residual convolutional network (8,737,921 parameters) with one logistic output, trained to flag the SCP-ECG statement LVH.
- **Input:** one 12-lead ECG, 10 seconds at 500 Hz, standard lead order, in calibrated millivolts with the mean of each lead removed (12 × 5,000 samples).
- **Output:** a probability that the ECG carries the LVH label. A decision threshold of 0.766 was fixed on the validation fold (maximum F1). Probabilities are inflated by class weighting and need recalibration in any new population.
- **Files:** the checkpoints are attached to the GitHub Release v1.0; `folds_raw_mv_s42` is the primary model (seeds 1 and 2 are also released). Licence: MIT.

## Intended use

Research on ECG-based detection of LVH, and benchmarking against conventional voltage criteria. The model is not a medical device, has not been validated against imaging, and must not be used to make clinical decisions.

## Training and evaluation data

Trained on PTB-XL recommended folds 1 to 8 (17,418 ECGs, 1,708 with the LVH label), validated on fold 9 and tested on fold 10 (2,198 ECGs, 214 LVH). External evaluation, with no retraining or recalibration: Ningbo (34,875 ECGs, 630 LVH) and Georgia (10,334 ECGs, 1,231 LVH). Labels in all sources are ECG interpretations.

## Performance

| Evaluation | AUC (95% CI) | In-house Sokolow-Lyon AUC | Difference (95% CI) |
| --- | --- | --- | --- |
| PTB-XL test fold | 0.953 (0.941–0.965) | 0.876 | 0.077 (0.049–0.108) |
| Ningbo | 0.975 (0.970–0.979) | 0.947 | 0.027 (0.021–0.034) |
| Georgia | 0.911 (0.904–0.919) | 0.790 | 0.122 (0.109–0.135) |

Confidence intervals are patient-cluster bootstrap intervals for the PTB-XL test fold and DeLong intervals for the external cohorts. At the validation threshold on the PTB-XL test fold, sensitivity was 68.7% (62.0–75.0%) and specificity 96.7% (95.8–97.5%), against 43.0% (36.5–49.7%) and 98.1% (97.4–98.6%) for Sokolow-Lyon voltage at 3.5 mV. The model flagged 37 of 78 LVH ECGs that were negative by both Sokolow-Lyon and Cornell voltage, with a false-positive rate of 2.0% in that group. Across three training runs the test AUC was 0.953 (SD 0.001).

## Calibration

As trained, the model overestimated risk on PTB-XL: calibration slope 0.76, calibration-in-the-large −1.58. Platt recalibration on the validation fold gave a slope of 1.05. In Ningbo and Georgia the calibration-in-the-large was −6.55 and −0.92, and PTB-XL recalibration did not correct it; use the ranking, or recalibrate locally.

## Subgroups

AUC by sex, age band, recording device and signal quality ranged from 0.926 to 0.967 (Supplementary Table S11); no heterogeneity test was significant after Holm adjustment. Race and ethnicity are not recorded in the data sources.

## Ethical considerations and limits

All data are de-identified and public. The labels are ECG report statements, so the model reproduces ECG interpretation; whether it detects anatomical hypertrophy has not been tested. It was developed on one dataset recorded with one manufacturer's devices. Amplitude calibration matters: the model consumes absolute voltage, and halving the input amplitude lowered the test AUC to 0.896.

## How to use

`load_model('folds_raw_mv_s42')` in `src/common.py` returns the network. Feed it a tensor of shape (batch, 12, 5000) in millivolts with each lead's mean removed, apply a sigmoid to the output logit, then compare with the threshold above or with a locally recalibrated one.
