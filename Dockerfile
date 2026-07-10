FROM pytorch/pytorch:2.1.2-cuda12.1-cudnn8-runtime

WORKDIR /opt/algorithm

# 安装基础依赖
RUN pip install --no-cache-dir \
    numpy \
    scipy \
    pandas \
    SimpleITK \
    scikit-image

# 复制所有代码
COPY . /opt/algorithm/

# Grand Challenge 约定入口
ENTRYPOINT ["python", "process.py"]
