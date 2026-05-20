# 🏥 Project 3 — RSNA Pneumonia Detection

## Overview
Complete medical imaging pipeline for pneumonia
detection on chest X-rays (26,684 DICOM images).

## Results

### Classification (EfficientNet-B0 V2)
| Metric    | t=0.50 | t=0.35 |
|-----------|--------|--------|
| AUC-ROC   | 0.8839 | 0.8839 |
| Recall    | 0.7421 | 0.8552 |
| Precision | 0.5747 | 0.4822 |
| F1-Score  | 0.6478 | 0.6167 |

> Threshold=0.35 chosen for medical priority (Recall)

### Segmentation (U-Net)
| Metric     | Score  |
|------------|--------|
| Dice Score | 0.6601 |
| IoU        | 0.4943 |

## Pipeline

## Key Concepts
- ✅ DICOM format (pydicom)
- ✅ Class imbalance → pos_weight=2.0
- ✅ EfficientNet-B0 Transfer Learning
- ✅ Threshold tuning (medical priority)
- ✅ U-Net segmentation (Dice=0.66)
- ✅ Grad-CAM explainability
- ✅ Clinical risk stratification


## Models
- EfficientNet-B0 V2 : `models/efficientnet_best_v2.pth`
- U-Net (124MB) : [Kaggle Dataset](https://kaggle.com/datasets/jeaneudegbada/rsna-models)

## Usage
```bash
pip install -r requirements.txt
python predict.py --image radio.dcm --show
```

## Docker
```bash
docker build -t rsna-demo .
docker run -v $(pwd)/images:/data rsna-demo \
  python predict.py --image /data/radio.dcm --show
```