ARG BASE_IMAGE=pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel
FROM ${BASE_IMAGE}
ARG TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"
ARG SAM2_BUILD_CUDA=1

ENV NVIDIA_VISIBLE_DEVICES=void \
    DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    TMPDIR=/opt/build-temp \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video,graphics \
    LIAMSAM_RFDETR_CACHE_DIR=/data/cache/rfdetr \
    MPLCONFIGDIR=/data/cache/matplotlib \
    LIAMSAM_SAM2_CKPT_DIR=/models \
    SAM2_BUILD_CUDA=${SAM2_BUILD_CUDA} \
    SAM2_BUILD_ALLOW_ERRORS=0 \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    MAX_JOBS=1

RUN for device in /dev/nvidia*; do \
        if [ -e "$device" ]; then echo "GPU device exposed during CPU image build: $device" >&2; exit 1; fi; \
    done \
    && mkdir -p /opt/build-temp /data/cache /models \
    && sed -i 's|http://|https://|g' /etc/apt/sources.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libx11-6 libxcb1 libxext6 libsm6 libice6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/liam_sam
COPY setup.py /opt/dependencies/setup.py
COPY docker/liam_live.requirements.txt /opt/dependencies/requirements.txt
# Resolve runtime dependencies separately so tracker edits reuse this layer.
RUN for device in /dev/nvidia*; do \
        if [ -e "$device" ]; then echo "GPU device exposed during CPU image build: $device" >&2; exit 1; fi; \
    done \
    && python -c "import ast, subprocess, sys; tree = ast.parse(open('/opt/dependencies/setup.py').read()); deps = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'REQUIRED_PACKAGES' for target in node.targets)); subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-build-isolation', '-r', '/opt/dependencies/requirements.txt', *deps])" \
    && python -m pip install --no-deps --force-reinstall opencv-python==4.11.0.86
COPY LICENSE LICENSE_cctorch NOTICE README.md INSTALL.md pyproject.toml setup.py MANIFEST.in ./
COPY liam_sam ./liam_sam
RUN for device in /dev/nvidia*; do \
        if [ -e "$device" ]; then echo "GPU device exposed during CPU image build: $device" >&2; exit 1; fi; \
    done \
    && python -m pip install --no-build-isolation --no-deps . \
    && cd /data \
    && python -m liam_sam.live --help \
    && if [ "$SAM2_BUILD_CUDA" = 1 ]; then python -c "import torch; from liam_sam import _C"; fi
COPY docker/live-liam_sam.entrypoint.sh /usr/local/bin/live-liam_sam-entrypoint
RUN for device in /dev/nvidia*; do \
        if [ -e "$device" ]; then echo "GPU device exposed during CPU image build: $device" >&2; exit 1; fi; \
    done \
    && chmod +x /usr/local/bin/live-liam_sam-entrypoint \
    && chmod -R a+rwX /data /opt/build-temp
ENV NVIDIA_VISIBLE_DEVICES=all
WORKDIR /data
ENTRYPOINT ["live-liam_sam-entrypoint"]
