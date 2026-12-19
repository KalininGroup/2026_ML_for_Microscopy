"""Splits the next-frame gain into its two parts (previous frame as network input / choice of lines), from results/next_frame_test.csv.
Interior PSNR, paired by frame. The first frame of each sequence is left out: every strategy measures the same lines there."""
from core import *
d=pd.read_csv(ROOT/"results/next_frame_test.csv"); d=d[d.t>d.groupby("seq").t.transform("min")] if (d.groupby("seq").t.nunique()>pd.Series({"S4_0616":54,"S5_NNN":79})).any() else d
P=d.pivot_table(index=["budget","seq","t"],columns="strategy",values="interior_PSNR"); print("frames",P.loc[.2].groupby("seq").size().to_dict())
for n,a,b in (("guided lines","adaptive","uniform"),("guided lines + previous frame","adaptive+prev","uniform"),("  of which previous frame alone","uniform+prev","uniform"),("  of which choice of lines","adaptive+prev","uniform+prev"),("guided + previous frame vs random","adaptive+prev","random")):
    z=(P[a]-P[b]).groupby(["seq","budget"]).agg(["mean","std",lambda v:100*(v>0).mean()]).round(2); z.columns=["mean dB","std","% frames better"]; print("\n"+n); print(z.to_string())
