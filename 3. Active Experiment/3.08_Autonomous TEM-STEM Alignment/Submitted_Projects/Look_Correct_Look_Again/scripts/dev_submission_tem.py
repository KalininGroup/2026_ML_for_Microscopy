"""Development shim, NOT a submission: lets the kit's evaluate.py score the package's TEM routine.

    temalign evaluate scripts/dev_submission_tem.py --task tem-focus-stig --seeds 1-10

It imports tem_align, which a real submission may not. The corrector is left alone.
"""

from tem_align.temfocus import focus_and_stigmate


def align(tem, task):
    if task["id"] == "tem-focus-stig":
        focus_and_stigmate(tem, task["target"]["df_true_nm"])
