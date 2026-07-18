# Pixal3D Web Demo (app.py / Gradio) - GPU image
#
# Uses the pre-built wheels listed in requirements-hfdemo.txt (natten, flash_attn,
# o_voxel, nvdiffrast, ...). These wheels are cp310 / torch2.6 / cu124 / linux_x86_64,
# so the base image must be CUDA 12.4 on Ubuntu 22.04 (Python 3.10).
#
# Dependencies are installed with uv into a venv at /opt/venv, which is put on PATH
# so `python` and installed console scripts resolve to that environment everywhere.
# The venv is created with `--seed` so it also contains pip: app.py re-installs the
# utils3d wheel at startup via `python -m pip install`, which needs pip present.
#
# NOTE: The pre-built kernels target H-series GPUs (see README). Building the image
# works on any host, but running the demo requires a compatible CUDA 12.4 GPU.
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

# System dependencies:
# - python3.10 / venv          : runtime interpreter for the cp310 wheels
# - git                        : install from git (MoGe)
# - curl / ca-certificates     : install uv
# - libgl / libegl / libglvnd  : nvdiffrast (EGL) + opencv
# - libglib2.0-0               : opencv runtime
# - ffmpeg                     : imageio-ffmpeg / video export
# - build-essential            : any residual source builds
# - cmake / ninja-build        : building natten from source for the local GPU arch
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 python3.10-dev python3.10-venv \
        git curl ca-certificates ffmpeg build-essential cmake ninja-build \
        libgl1 libgl1-mesa-glx libegl1 libgles2 libglvnd0 libglib2.0-0 \
        libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Install uv (static binary) into /usr/local/bin.
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

# Create the venv with uv (--seed installs pip too, needed by app.py at startup)
# and put it first on PATH so `python`, console scripts, and app.py's own
# `python -m pip install` all target this environment.
ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=600 \
    UV_INDEX_STRATEGY=unsafe-best-match \
    UV_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu124
RUN uv venv --seed --python 3.10 "$VIRTUAL_ENV"

WORKDIR /app

# Install Python dependencies first so this layer is cached across code changes.
COPY requirements-hfdemo.txt ./requirements-hfdemo.txt
RUN uv pip install -r requirements-hfdemo.txt

# app.py imports `spaces` (HF ZeroGPU decorator; no-op off HF) and optionally
# `nest_asyncio`; neither is listed in the requirements files.
#
# NOTE: do NOT install the PyPI `flash-attn` (v2) here. requirements-hfdemo.txt
# already provides FlashAttention-3 as a pre-built wheel (imported as
# `flash_attn_interface`, selected via ATTN_BACKEND=flash_attn_3 below). The v2
# `flash-attn` only ships as an sdist and would compile from source, which fails
# under uv build isolation ("No module named 'torch'") and is not needed.
RUN uv pip install spaces nest_asyncio

# The natten wheel in requirements-hfdemo.txt is pre-built for H-series GPUs
# (Hopper, sm_90) only. On other architectures it fails at runtime with
# "no kernel image is available for execution on the device". Rebuild natten
# from source for the target GPU architecture (default sm_86 = Ampere / RTX
# A6000). Override at build time, e.g. `--build-arg NATTEN_CUDA_ARCH=8.9`.
# --no-build-isolation lets the build see the venv's already-installed torch.
ARG NATTEN_CUDA_ARCH=8.6
ARG NATTEN_N_WORKERS=8
ENV CUDA_HOME=/usr/local/cuda
# --no-deps is REQUIRED: without it, --force-reinstall re-resolves natten's
# `torch` dependency and upgrades torch (2.6.0 -> latest) off the pytorch index,
# which breaks the pinned torch==2.6.0 / torchvision==0.21.0 pairing
# ("operator torchvision::nms does not exist") and every other cu124/torch2.6
# pre-built wheel. --no-deps builds natten against the already-installed torch.
RUN NATTEN_CUDA_ARCH="${NATTEN_CUDA_ARCH}" NATTEN_N_WORKERS="${NATTEN_N_WORKERS}" \
    uv pip install --no-build-isolation --no-deps --force-reinstall --no-cache natten==0.21.0

# utils3d wheel (app.py force-reinstalls this at startup; pre-install so the demo
# can also run offline / without re-downloading).
RUN uv pip install --force-reinstall --no-deps \
    https://github.com/LDYang694/Storages/releases/download/20260430/utils3d-0.0.2-py3-none-any.whl

# A transitive dependency pulls in the non-headless `opencv-python` (5.x), whose
# wheel is built WITHOUT OpenEXR support and shadows the pinned
# `opencv-python-headless==4.12.0.88` as the imported `cv2`. That makes
# cv2.imread(*.exr) return None -> the HDRI EnvMap loading crashes with
# "(-215:Assertion failed) !_src.empty() in function 'cvtColor'". Remove the
# non-headless build and restore the headless one (which ships OpenEXR).
RUN uv pip uninstall opencv-python || true; \
    uv pip install --force-reinstall --no-deps opencv-python-headless==4.12.0.88

# Application code
COPY . .

# Model / HF cache lives here (mount a volume in compose to persist downloads).
# ATTN_BACKEND=flash_attn_3 selects the pre-built FlashAttention-3 wheel
# (import flash_attn_interface); the app's own default is `flash_attn` (v2),
# which is not installed. Read by both pixal3d/modules/attention/config.py and
# pixal3d/modules/sparse/config.py.
ENV HF_HOME=/app/cache/huggingface \
    OPENCV_IO_ENABLE_OPENEXR=1 \
    ATTN_BACKEND=flash_attn_3 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860

EXPOSE 7860

CMD ["python", "app.py"]
