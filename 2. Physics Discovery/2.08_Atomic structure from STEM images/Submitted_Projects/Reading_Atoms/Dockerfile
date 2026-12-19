# Reproducible image for Task 2.8. Needs an NVIDIA GPU (>= 24 GB) and the NVIDIA container toolkit.
#   docker build -t stem2struct .
#   docker run --gpus all -v $PWD/out:/work/out stem2struct            # rebuild adapter, predict, score
#   docker run --gpus all -e TRAIN=1 -v $PWD/out:/work/out stem2struct # retrain from scratch first
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends git build-essential && rm -rf /var/lib/apt/lists/*
WORKDIR /work
COPY environment.yml .
# install the pinned pip packages from environment.yml
RUN python - <<'PY' > requirements.txt
import re
print("\n".join(l.split("- ",1)[1].strip() for l in open("environment.yml") if re.match(r"\s+- [A-Za-z_\-]+==", l)))
PY
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV HF_HOME=/work/.hf_cache
ENTRYPOINT ["bash", "run.sh"]
