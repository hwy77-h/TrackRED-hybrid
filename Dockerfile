FROM pytorch/pytorch:2.1.2-cuda12.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV ZEROTUNE_SAM2_ROOT=/opt/sam2
ENV ZEROTUNE_SAM2_CHECKPOINT=/opt/checkpoints/sam2.1_hiera_small.pt
ENV ZEROTUNE_SAM2_CONFIG=configs/sam2.1/sam2.1_hiera_s.yaml
ENV ZEROTUNE_DEVICE=cuda
ENV PYTHONPATH=/opt/algorithm:/opt/sam2

WORKDIR /opt/algorithm

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    numpy \
    scipy \
    pandas \
    SimpleITK \
    scikit-image \
    pillow \
    hydra-core==1.3.2 \
    iopath==0.1.10

RUN git clone --depth 1 https://github.com/facebookresearch/sam2.git /opt/sam2 \
    && mkdir -p /opt/checkpoints \
    && python -c "import urllib.request; urllib.request.urlretrieve('https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt', '/opt/checkpoints/sam2.1_hiera_small.pt')"

COPY . /opt/algorithm/

ENTRYPOINT ["python", "process.py"]
