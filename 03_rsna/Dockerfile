FROM pytorch/pytorch:2.0.0-cuda11.7-cudnn8-runtime

LABEL maintainer="Eudes Gbada"
LABEL description="RSNA Pneumonia Detection - EfficientNet + U-Net"

WORKDIR /app

RUN apt-get update && apt-get install -y \
    libglib2.0-0 libsm6 libxext6 \
    libxrender-dev libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY predict.py .
COPY models/ ./models/

RUN mkdir -p /data

ENV PYTHONUNBUFFERED=1

CMD ["python", "predict.py", "--help"]