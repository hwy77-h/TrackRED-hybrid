FROM --platform=linux/amd64 pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONWARNINGS=ignore \
    PYTHONPATH=/opt/app:/opt/app/sam2_repo \
    ZEROTUNE_SAM2_ROOT=/opt/app/sam2_repo \
    ZEROTUNE_SAM2_CHECKPOINT=/opt/ml/model/model.pt \
    ZEROTUNE_SAM2_CONFIG=configs/sam2.1/sam2.1_hiera_t.yaml \
    ZEROTUNE_DEVICE=cuda \
    ZEROTUNE_WORK_DIR=/tmp/zerotune_work

RUN groupadd -r user && useradd -m --no-log-init -r -g user user

WORKDIR /opt/app

RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates git && \
    rm -rf /var/lib/apt/lists/*

COPY --chown=user:user requirements.txt /opt/app/
RUN python -m pip install --no-cache-dir --no-color --requirement /opt/app/requirements.txt
RUN git clone --depth 1 https://github.com/facebookresearch/sam2.git /opt/app/sam2_repo && \
    python -m pip install --no-cache-dir -e /opt/app/sam2_repo

COPY --chown=user:user . /opt/app/

RUN mkdir -p /output/images/mri-linac-series-targets /tmp/zerotune_work && \
    chown -R user:user /opt/app /output /tmp/zerotune_work

USER user

ENTRYPOINT ["python", "/opt/app/process.py"]

