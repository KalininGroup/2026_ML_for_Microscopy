import json; d=json.load(open("stress.json"))
print("pts scenario | RMSE lin/u/qr | peak | adhesion | share worse than lin u/qr | u: AUC maha,loo; flag either~max ; fallback med/p95 | qr same")
for k,v in d.items():
    m,n=k.split("|"); g=lambda q:"/".join(f"{v[p][q][0]:.2f}" for p in("lin","u","qr"))
    s=f"{m} {n:24s}| {g('rmse'):18s}| {g('peak'):16s}| {g('adhesion'):18s}| {v['u']['worse']:.2f}/{v['qr']['worse']:.2f}"
    for p in("u","qr"):
        a=v[p]["alarm"]; c=v[p]["ci"]["rmse"]; s+=f" | {p} CI {c[0]:+.2f},{c[1]:+.2f} bad {v[p]['bad']:.2f} auc {a['maha']['auc']:.2f},{a['loo_rel']['auc']:.2f} flag {a['maha']['flag']:.2f},{a['loo_rel']['flag']:.2f} fb {v[p]['fallback'][0]:.1f}/{v[p]['fallback'][1]:.1f}"
    print(s)
