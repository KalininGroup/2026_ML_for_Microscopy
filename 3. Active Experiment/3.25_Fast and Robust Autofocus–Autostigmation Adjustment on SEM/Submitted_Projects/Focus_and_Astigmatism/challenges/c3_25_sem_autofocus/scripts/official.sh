# Final check with the kit's evaluate_controller, on a CPU (32 processes). Run from the repository root, after train2.sh.
. venv325/bin/activate; cd challenges/c3_25_sem_autofocus; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
time python controller.py 32 2>&1 | grep -v Warn
