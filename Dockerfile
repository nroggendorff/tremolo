FROM public.ecr.aws/deep-learning-containers/pytorch-training:2.10.0-gpu-py313-cu130-ubuntu22.04-sagemaker

RUN apt-get update && apt-get install -y libsndfile1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app/

RUN pip install --no-cache-dir diffusers datasets soundfile scipy numpy safetensors tqdm

COPY TheSpheresDataset-Multichannel TheSpheresDataset-Multichannel
COPY --exclude=TheSpheresDataset-Multichannel . .

CMD ["python", "train.py"]
