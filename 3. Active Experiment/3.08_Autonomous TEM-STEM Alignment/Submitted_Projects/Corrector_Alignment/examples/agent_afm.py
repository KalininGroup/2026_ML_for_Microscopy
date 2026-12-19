# claude tunes the AFM feedback loop on its own, then images the sample
# needs credentials: ANTHROPIC_API_KEY, or `ant auth login`
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mickit.scope import AFM
from mickit.agent import run_agent, afm_tools

afm = AFM()

system = ("You are operating an atomic force microscope (a digital twin). Work like a careful "
          "experimentalist: say what you expect before each measurement, use as few measurements "
          "as you can, and base conclusions on the numbers the tools return.")

task = ("The feedback integral gain I is not tuned. Find a value of I that makes trace and retrace "
        "agree, explain the tradeoff you see between low and high gain, then take one height image "
        "at your chosen I and describe the surface. Finish with a short report: chosen I, the "
        "trace/retrace mismatch at that I, and how many measurements you used.")

run_agent(task, afm_tools(afm), system=system, max_steps=25, name="afm-pid")
