# Build from the root of the repository:
#   docker build -f container/Dockerfile -t ristretto .
# Add --build-arg GPU=cuda to support NVIDIA GPUs, or GPU=amdgpu:gfx942 for AMD GPUs of this architecture.
FROM julia:1.13.4

COPY Project.toml LICENSE.txt /opt/ristretto/
COPY src /opt/ristretto/src
COPY ext /opt/ristretto/ext
COPY deps /opt/ristretto/deps
COPY server /opt/ristretto/server
COPY container/install.sh container/run.sh /opt/ristretto/container/

ARG GPU=
RUN sh /opt/ristretto/container/install.sh $GPU

EXPOSE 8642 9002
ENTRYPOINT ["sh", "/opt/ristretto/container/run.sh"]
