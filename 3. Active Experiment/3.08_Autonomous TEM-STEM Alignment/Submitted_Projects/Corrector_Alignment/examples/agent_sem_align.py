# claude aligns the EDMORE SEM twin using only what an operator sees, then we score it
# against the hidden ground truth. needs the EDMORE app running and anthropic credentials
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mickit.edmore import SEM, call, tools, sem_error
from mickit.agent import run_agent

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 2
call(SEM, "new_misalignment", seed=seed)
call(SEM, "go_to_stub", stub="tin_balls")
before = sem_error()

system = ("You are operating a ZEISS-style SEM (a digital twin) through its tools. Work like a careful "
          "operator: look at images before and after each change, change one thing at a time, and keep "
          "the number of acquisitions low.")
task = ("The column has unknown astigmatism, aperture misalignment and stigmator centring errors. "
        "Align it as well as you can on the tin balls specimen. Note that the built-in align tool reports "
        "'ok' even when the column is visibly off, so judge from the images yourself. "
        "When done, report what you changed and the final stigmator and aperture settings.")

run_agent(task, tools(SEM), system=system, max_steps=40, name=f"sem-align-{seed}")
after = sem_error()
print("before:", {k: round(v, 3) for k, v in before.items()})
print("after: ", {k: round(v, 3) for k, v in after.items()})
