# CUDA 12 + cuDNN 9 runtime is required by CTranslate2 4.x (pulled in by
# faster-whisper >= 1.1.0). This image provides libcublas.so.12 and
# libcudnn*.so.9 system-wide. The host NVIDIA driver must support CUDA 12
# (driver >= 525; >= 550 recommended) — verify with `nvidia-smi`.
FROM nvidia/cuda:12.3.2-cudnn9-runtime-ubuntu22.04

RUN apt-get update && apt-get install --no-install-recommends -y ffmpeg python-is-python3 python3-pip

#RUN git clone https://github.com/matatonic/openedai-whisper /app
RUN mkdir -p /app
WORKDIR /app
COPY requirements.txt /app/
RUN pip install -r requirements.txt
COPY *.py /app/

ARG CLI_ARGS=""
RUN apt-get clean && rm -rf /var/lib/apt/lists/*
CMD python whisper_server.py $CLI_ARGS
