\# 🖼️ Project 2 — CIFAR-10 : CNN Baseline vs Transfer Learning



\## Overview

Complete Deep Learning pipeline comparing a CNN built from scratch

vs ResNet18 Transfer Learning on CIFAR-10 dataset (60,000 images, 10 classes).



\## 🎯 Results



| Model | Test Accuracy | Epochs | Params Trained |

|-------|--------------|--------|----------------|

| CNN Baseline | 83.20% | 50 | 8.7M (100%) |

| \*\*ResNet18 TL\*\* | \*\*95.35%\*\* | \*\*20\*\* | \*\*7M (62%)\*\* |

| \*\*Gain\*\* | \*\*+12.15%\*\* | \*\*2.5x less\*\* | ImageNet weights |



> ResNet18 surpasses CNN Baseline from the \*\*very first epoch\*\* (89.88% vs 44.80%)



\## 📁 Project Structure

02\_cifar10/

├── cifar10-01-step1-setup.ipynb

├── cifar10-02-data-exploration.ipynb

├── cifar10-03-step3-preprocessing-rgb.ipynb

├── cifar10-04-step4-cnn-baseline.ipynb

├── cifar-05-step-cnntraining.ipynb

├── cifar10-06step-evaluation-test-set.ipynb

├── cifar10-07-step-training-transfer-learning.ipynb

├── cifar10-08-step-evaluation-resnet-sur-test-set.ipynb

├── cifar10-09-step-gradcam.ipynb

├── figures/                    ← all visualizations

├── models/                     ← trained models

│   ├── cifar\_cnn\_best.pth      ← CNN Baseline (83.20%)

│   └── resnet18\_best.pth       ← ResNet18 TL (95.35%)

├── predict.py                  ← inference script

├── Dockerfile                  ← containerization

└── requirements.txt

\## 🧠 Key Concepts



\- ✅ RGB normalization (per channel — R, G, B separately)

\- ✅ Data augmentation (HFlip + RandomCrop — train only)

\- ✅ CNN from scratch (baseline)

\- ✅ Transfer Learning ResNet18 (ImageNet → CIFAR-10)

\- ✅ Partial fine-tuning (frozen layers)

\- ✅ Differential Learning Rates

\- ✅ Grad-CAM explainability

\- ✅ Docker deployment



\## 🏗️ Architecture



\### CNN Baseline

\## 📊 Key Visualizations



\### Training Curves

!\[baseline](figures/09\_training\_curves\_baseline.png)



\### Comparison CNN vs ResNet18

!\[comparison](figures/14\_comparaison\_baseline\_resnet18.png)



\### Grad-CAM — Where does the model look ?

!\[gradcam](figures/15\_gradcam\_par\_classe.png)



\### Errors Analysis

!\[errors](figures/16\_gradcam\_erreurs.png)



\## 🐳 Docker



```bash

\# Build

docker build -t cifar10-demo .



\# Predict on your image

docker run -v $(pwd)/images:/data cifar10-demo \\

&#x20; python predict.py --image /data/image.jpg --show

```



\## 🔧 Local Usage



```bash

\# Install dependencies

pip install -r requirements.txt



\# Predict

python predict.py --image my\_image.jpg --show

```



\## 💡 Transfer Learning Key Insight

