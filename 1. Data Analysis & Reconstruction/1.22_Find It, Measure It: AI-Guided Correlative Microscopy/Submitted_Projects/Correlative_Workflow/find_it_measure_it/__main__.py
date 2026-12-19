import io
import sys

from find_it_measure_it.cli import main

if __name__ == "__main__":
    # With -E, Python ignores PYTHONUTF8 and, in a Windows pipe, would write in the local code page.
    for pipeline in (sys.stdout, sys.stderr):
        if isinstance(pipeline, io.TextIOWrapper):
            pipeline.reconfigure(encoding="utf-8")
    sys.exit(main())
