import csv

# --- settings ---
CTF = "results/ctf_challenge_calibrated.csv"
DIFF = "results/diff_challenge.csv"
OUT = "predictions.csv"

# --- merge both parts into the submission format ---
rows = []
for r in csv.DictReader(open(CTF)):
    rows.append([r["case"], r["defocus_nm"], r["astigmatism_nm"], r["astigmatism_deg"], "", ""])
for r in csv.DictReader(open(DIFF)):
    rows.append([r["case"], "", "", "", r["specimen"], r["a_A"]])
with open(OUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["case", "defocus_nm", "astigmatism_nm", "astigmatism_deg", "specimen", "a_A"])
    w.writerows(rows)
print("wrote", OUT, len(rows), "cases")
