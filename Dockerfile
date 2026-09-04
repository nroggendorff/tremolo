FROM pytorch/pytorch:2.14.0-cuda13.0-cudnn9-runtime

RUN apt-get update && apt-get install -y libsndfile1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app/

RUN pip install --no-cache-dir --break-system-packages \
    diffusers==0.38.0 \
    datasets==5.0.0 \
    soundfile==0.14.0 \
    scipy==1.15.3 \
    numpy==2.2.6 \
    safetensors==0.8.0 \
    tqdm==4.68.3 \
    accelerate

COPY TheSpheresDataset-Multichannel TheSpheresDataset-Multichannel
COPY --exclude=TheSpheresDataset-Multichannel . .

CMD ["python", "train.py"]
