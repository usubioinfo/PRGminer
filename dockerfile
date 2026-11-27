FROM continuumio/miniconda3:latest

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /opt/PRGminer

COPY environment.yml /tmp/environment.yml
COPY . /opt/PRGminer

RUN conda env create -f /tmp/environment.yml && \
    conda clean -afy

ENV CONDA_DEFAULT_ENV=PRGminer
ENV PATH=/opt/conda/envs/PRGminer/bin:$PATH

ENTRYPOINT ["PRGminer"]
CMD ["-h"]
