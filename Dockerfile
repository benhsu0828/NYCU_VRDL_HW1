FROM --platform=linux/arm64 nvidia/cuda:13.0.0-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y python3 python3-pip python3-venv && rm -rf /var/lib/apt/lists/*
RUN pip3 install --upgrade pip
# On ARM64, default PyPI wheels are more broadly available than cu121-specific wheels.
RUN pip3 install torch torchvision
RUN pip3 install transformers accelerate tqdm pillow

WORKDIR /workspace