# ============================================================
# Dockerfile — ResNet18 CIFAR-10
# ============================================================
# Build  : docker build -t cifar10-demo .
# Predict: docker run cifar10-demo \
#            python predict.py --image /data/mon_image.jpg
# ============================================================

FROM pytorch/pytorch:2.0.0-cuda11.7-cudnn8-runtime

# Métadonnées
LABEL maintainer="Eudes Gbada"
LABEL description="ResNet18 CIFAR-10 classifier - 95.35% accuracy"
LABEL version="1.0"

# Dossier de travail
WORKDIR /app

# Installer les dépendances système
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Installer les dépendances Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copier le code
COPY predict.py .
COPY models/    ./models/

# Dossier pour les images à tester
RUN mkdir -p /data

# Variables d'environnement
ENV PYTHONUNBUFFERED=1
ENV MODEL_PATH=/app/models/resnet18_best.pth

# Commande par défaut
CMD ["python", "predict.py", "--help"]