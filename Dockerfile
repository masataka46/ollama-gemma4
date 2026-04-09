FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV OLLAMA_HOST=0.0.0.0:11434
ENV OLLAMA_MODELS=/models

RUN apt-get update && apt-get install -y \
    bash \
    ca-certificates \
    curl \
    libstdc++6 \
    procps \
    pciutils \
    zstd \
    python3 \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL https://ollama.com/download/ollama-linux-amd64.tar.zst \
    | tar --zstd -x -C /usr

RUN pip install requests==2.33.1

WORKDIR /root
EXPOSE 11434

CMD ["ollama", "serve"]