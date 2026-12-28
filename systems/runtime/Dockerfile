FROM nvidia/cuda:12.6.3-runtime-ubuntu22.04
# Only runtime libraries. The launcher binds the CPU-specific build,
# placement, key file, and GGUF directory read-only at execution time.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    python3 libgomp1 libssl3 libstdc++6 && apt-get clean
WORKDIR /app
CMD ["python3", "--version"]
