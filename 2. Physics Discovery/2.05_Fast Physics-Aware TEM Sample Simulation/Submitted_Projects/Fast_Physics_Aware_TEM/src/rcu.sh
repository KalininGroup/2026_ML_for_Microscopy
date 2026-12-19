# run a script of unet/ on a compute node: rcu.sh [srun options --] SCRIPT ARGS
cd /path/to/hakthon/work/unet; source ../../env.sh
O=(); while [[ "$*" == *" -- "* && "$1" != "--" ]]; do O+=("$1"); shift; done; [ "$1" = "--" ] && shift
[ ${#O[@]} = 0 ] && O=(-p deflt_short -c1 --mem-per-cpu=8000 -t 29)
srun -A YOUR_ACCOUNT -n1 -J hk_dbg -u "${O[@]}" python -u "$@" 2>&1 </dev/null | grep -vE "srun: (job|lua)|job_submit|TIME_SLOT"
