import numpy as np
from envsem import *
from mlm3.sem import open_session
from s1_tool import S1Tool
s = open_session("S1-a", 10, prefer="harness"); m = s.sem
print("start focus-surf um", (m.wd_focus_mm()-m.stage_wd_mm())*1e3, "astig", m._astig_m())
t = S1Tool(s.twin, 2.0, "1024 * 768")
t.run()
print("end focus-surf um", (m.wd_focus_mm()-m.stage_wd_mm())*1e3, "stig", m.stig, "astig", m._astig_m())
