# Environment and training data, on a CPU (18 processes). Run from the repository root. The kits are pinned to the commits we used; Rust is installed inside the repository folder.
W=$PWD; export CARGO_HOME=$W/.cargo RUSTUP_HOME=$W/.rustup PATH=$W/.cargo/bin:$PATH
[ -d ext/tem_sim ] || git clone -q https://github.com/cab-ucf/tem_sim ext/tem_sim; git -C ext/tem_sim checkout -q 1cd77760d3582ac246142755f1dd9da1286b8895
[ -d ext/tem_cnt_data ] || git clone -q https://github.com/cab-ucf/tem_cnt_data ext/tem_cnt_data; git -C ext/tem_cnt_data checkout -q 712f1dde2f2ba13ff134bf9514467d3dd447f57f
[ -x $W/.cargo/bin/cargo ] || curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal --no-modify-path
[ -d venv ] || python -m venv --system-site-packages venv      # takes PyTorch from the system's Python
. venv/bin/activate
which cc || conda install -y -q -c conda-forge gcc_linux-64
python -c "import temtwin" 2>/dev/null || pip install -q ./ext/tem_sim/py
pip install -q opencv-python-headless==4.11.0.86 scikit-image
python -c "import temtwin, cv2, skimage, torch, numpy; print('ENV OK', numpy.__version__, torch.__version__)"
cd challenges/c3_06_nanotube_diameters; D=../../outputs/3.06/data; mkdir -p $D
export TEM_GPU=0 RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
{ for k in 900 901 $(seq 1 32); do [ $k -le 20 -o $k -ge 900 ] && echo survey $k; echo zoom $k; done; } |
  xargs -P 18 -L 1 bash -c '[ -f '$D'/$0_$1.npz ] || python make_data.py $0 160 $1 '$D'/$0_$1.npz || echo FAILED $0 $1' || true
ls $D | wc -l; echo ALL DONE
