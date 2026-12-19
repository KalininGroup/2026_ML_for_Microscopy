import numpy as np,math,csv,itertools
E={r['element']:(int(r['Z']),float(r['covalent_A'])) for r in csv.DictReader(open('data/element_properties_complete.csv'))}
def features(v,el,geo,sols,priors):
 dist,near,adj,perms=geo;ks,pair,ratio,cn=priors;m=len(adj);h=len(el)
 ks=ks.get((h,sum(v),m),{});Y=np.stack([s[2] for s in sols]);occ=Y.sum(2)
 terms=np.zeros((len(sols),6));terms[:,0]=[s[0] for s in sols]
 terms[:,1]=[-math.log((ks.get(k,0)+.5)/(sum(ks.values())+6)) for _,k,_ in sols]
 mix=Y/occ[:,:,None];count=0
 for a,b in zip(*np.triu_indices(m,1)):
  if not (adj[a,b] or adj[b,a]):continue
  d=dist[a,b];count+=1
  for j,x in enumerate(el):
   for l,y in enumerate(el):
    p=mix[:,a,j]*mix[:,b,l];key='-'.join(sorted([x,y]))
    if key in pair:
     u,s,n=pair[key];terms[:,2]+=p*(min(9,((d-u)/max(s,.2))**2)-1)*n/(n+8)
    u,s,n=ratio;terms[:,3]+=p*min(9,((d/(E[x][1]+E[y][1])-u)/max(.12,s))**2)
 terms[:,2:4]/=max(1,count)
 for j,x in enumerate(el):
  f=cn.get(x,{})
  for a,c in enumerate(adj.sum(1)):
   lookup=[-math.log((f.get((c,l),0)+.5)/(sum(f.values())+30)) for l in range(6)]
   terms[:,4]+=mix[:,a,j]*np.take(lookup,occ[:,a])/m
 for perm in perms:
  terms[:,5]+=(Y!=Y[:,perm,:]).any(2).mean(1)/len(perms)
 return terms
def baselines(v,m,rng,random):
 out=[];seen=set()
 feasible=[k for k in range(1,12//sum(v)+1) if max(2,m)<=k*sum(v)<=5*m]
 for a in range(28):
  k=rng.choice(feasible) if random else feasible[min(a//7,len(feasible)-1)]
  atoms=np.repeat(np.arange(len(v)),np.array(v)*k)
  if random or a%7:rng.shuffle(atoms)
  seq=list(range(m))
  if random:
   for _ in atoms[m:]:seq.append(int(rng.choice(np.where(np.bincount(seq,minlength=m)<5)[0])))
  else:seq+=list(np.arange(len(atoms)-m)%m)
  y=np.zeros((m,len(v)),int);np.add.at(y,(seq,atoms),1)
  if y.tobytes() not in seen:out.append((0.,int(k),y));seen.add(y.tobytes())
  if len(out)==5:break
 return out
