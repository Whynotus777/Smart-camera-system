# One image for every store role (record, live, clips, retention, status), so a store runs exactly the
# code and TensorRT version its engines were built with; roles differ only by their command.
ARG BASE=nvcr.io/nvidia/pytorch:25.03-py3
ARG ENGINE_DEPS="transformers onnx onnxruntime"
FROM ${BASE}
ARG ENGINE_DEPS

# ffmpeg records and cuts clips; GStreamer + nvcodec gives the live role NVDEC decode (scs.ingest.gst);
# chronyc lets status read the host chronyd's NTP offset over host networking (scs.site.clock).
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        chrony ffmpeg python3-gi gir1.2-gstreamer-1.0 gir1.2-gst-plugins-base-1.0 gstreamer1.0-tools \
        gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-libav \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/scs
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
# Editable so configs/camera_profiles resolves next to the code; torch and TensorRT come from the base image.
# transformers + onnx are only for building engines on site (README_STORE_ZERO.md, "Build engines").
RUN pip install --no-cache-dir -e ".[perception,upload]" $ENGINE_DEPS \
    && python -m scs.site fetch-models  # the pinned face and person detectors (checked by sha256)

ENV PYTHONUNBUFFERED=1 TZ=UTC NVIDIA_DRIVER_CAPABILITIES=compute,utility,video
ENTRYPOINT ["python", "-m", "scs.site"]
