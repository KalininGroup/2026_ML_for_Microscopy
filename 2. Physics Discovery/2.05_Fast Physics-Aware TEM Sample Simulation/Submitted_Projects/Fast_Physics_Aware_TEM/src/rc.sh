# run a development script on a compute node: rc.sh SCRIPT ARGS
cd /path/to/hakthon/work; source ../env.sh
srun -A YOUR_ACCOUNT -p deflt_short -n1 -c1 --mem-per-cpu=8000 -t 25 -J hk_dbg -u python -u "$@" 2>&1 </dev/null | grep -vE "srun: (job|lua)|job_submit|TIME_SLOT"
