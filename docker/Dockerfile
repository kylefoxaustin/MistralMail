FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y \
    python3.10 python3-pip git wget curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CRITICAL FOR RTX 5090 SUPPORT!
# Install PyTorch with CUDA 12.8 - required for sm_120 architecture
RUN pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

RUN pip3 install --no-cache-dir \
    transformers accelerate peft bitsandbytes \
    datasets flask scipy sentencepiece

COPY models/ /app/models/
COPY data/mistral_v2_training.jsonl /app/data/
COPY scripts/*.py /app/
COPY docker/startup.sh /app/

RUN chmod +x /app/startup.sh

EXPOSE 8081
ENTRYPOINT ["/app/startup.sh"]
