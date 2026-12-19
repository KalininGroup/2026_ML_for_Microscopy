# docker build -t c208 . ; docker run --rm -v "$PWD/../../data:/w/data:ro" -v "$PWD/../../outputs:/w/outputs" c208 16
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==2.5.5 scipy==1.18.1 scikit-learn==1.10.0 pyarrow==26.0.1 pillow==13.0.0 pymatgen==2026.10.24 pymatgen-core==2026.12.15 jarvis-tools==2026.6.12
COPY . /w/challenges/c2_08_structure_from_stem
WORKDIR /w/challenges/c2_08_structure_from_stem
ENTRYPOINT ["./run.sh"]
