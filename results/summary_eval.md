# Results on the eval split (recording level, threshold 0.5)

| Model | Accuracy | Balanced acc. | Precision | Recall | F1 | EER | EER threshold | AUC |
|---|---|---|---|---|---|---|---|---|
| cnn_linear_enhanced | 61.31 | 78.38 | 99.98 | 56.87 | 72.50 | 19.43 | 0.000 | 0.887 |
| cnn_linear_original | 55.56 | 75.07 | 99.92 | 50.48 | 67.08 | 20.45 | 0.000 | 0.883 |
| cnn_mel_enhanced | 54.37 | 74.49 | 99.96 | 49.14 | 65.89 | 26.28 | 0.000 | 0.810 |
| cnn_mel_original | 52.93 | 73.73 | 99.99 | 47.52 | 64.42 | 23.92 | 0.000 | 0.841 |
| svm_mel_enhanced | 48.64 | 64.36 | 96.07 | 44.55 | 60.87 | 34.00 | 0.292 | 0.721 |
| svm_mel_original | 54.41 | 67.50 | 96.52 | 51.00 | 66.73 | 30.77 | 0.296 | 0.753 |

All values except threshold and AUC are percentages. Precision, recall and F1 treat AI-generated speech as the positive class.

## Experiment 1: CNN vs SVM

| Baseline | Compared with | EER (baseline) | EER (compared) | Change in EER (points) |
|---|---|---|---|---|
| svm_mel_original | cnn_mel_original | 30.77 | 23.92 | -6.85 |
| svm_mel_enhanced | cnn_mel_enhanced | 34.00 | 26.28 | -7.72 |

## Experiment 2: effect of image processing

| Baseline | Compared with | EER (baseline) | EER (compared) | Change in EER (points) |
|---|---|---|---|---|
| cnn_mel_original | cnn_mel_enhanced | 23.92 | 26.28 | +2.37 |
| svm_mel_original | svm_mel_enhanced | 30.77 | 34.00 | +3.23 |
| cnn_linear_original | cnn_linear_enhanced | 20.45 | 19.43 | -1.02 |

## Experiment 3: log-mel vs linear spectrogram

| Baseline | Compared with | EER (baseline) | EER (compared) | Change in EER (points) |
|---|---|---|---|---|
| cnn_mel_original | cnn_linear_original | 23.92 | 20.45 | -3.47 |
| cnn_mel_enhanced | cnn_linear_enhanced | 26.28 | 19.43 | -6.86 |

## EER per attack system (%)

| Model | A07 | A08 | A09 | A10 | A11 | A12 | A13 | A14 | A15 | A16 | A17 | A18 | A19 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cnn_linear_enhanced | 0.02 | 0.06 | 0.02 | 36.90 | 1.24 | 51.06 | 46.78 | 0.39 | 13.29 | 0.10 | 19.19 | 9.75 | 0.38 |
| cnn_linear_original | 0.00 | 0.06 | 0.12 | 34.48 | 5.58 | 47.48 | 50.67 | 0.33 | 12.63 | 0.12 | 23.97 | 10.09 | 0.35 |
| cnn_mel_enhanced | 0.12 | 0.11 | 0.34 | 46.85 | 14.24 | 61.07 | 58.65 | 3.17 | 43.63 | 0.63 | 17.60 | 22.20 | 0.53 |
| cnn_mel_original | 0.06 | 0.02 | 0.12 | 45.85 | 7.49 | 59.55 | 48.28 | 1.87 | 31.95 | 0.16 | 14.29 | 25.52 | 0.26 |
| svm_mel_enhanced | 20.47 | 20.21 | 16.53 | 32.37 | 26.27 | 47.27 | 41.19 | 34.71 | 50.31 | 26.50 | 45.87 | 35.92 | 28.82 |
| svm_mel_original | 25.74 | 18.58 | 16.12 | 33.70 | 27.29 | 47.25 | 36.96 | 34.18 | 42.29 | 29.49 | 32.86 | 27.00 | 24.88 |
