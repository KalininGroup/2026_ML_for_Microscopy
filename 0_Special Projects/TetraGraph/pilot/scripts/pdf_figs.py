import pymupdf, re, os, sys, json
PAPER='/paper'; OUT='/out'; DBG='/dbg'
PII={'S0008884626000128':'10.1016_j.cemconres.2026.108143','S0008884625000729':'10.1016_j.cemconres.2025.107853','S0008884626000116':'10.1016_j.cemconres.2026.108142','S0950061821029949':'10.1016_j.conbuildmat.2021.125252','S0950061823009509':'10.1016_j.conbuildmat.2023.131237','S0950061825024882':'10.1016_j.conbuildmat.2025.142337','S095006182503908X':'10.1016_j.conbuildmat.2025.143757','S0950061825049761':'10.1016_j.conbuildmat.2025.144824','S0950061825049773':'10.1016_j.conbuildmat.2025.144825','S0950061825051438':'10.1016_j.conbuildmat.2025.144991','S0950061826007440':'10.1016_j.conbuildmat.2026.145842','S0958946523002469':'10.1016_j.cemconcomp.2023.105172','S0958946523004870':'10.1016_j.cemconcomp.2023.105413','S0958946525005049':'10.1016_j.cemconcomp.2025.106422'}
R=pymupdf.Rect
def clean(s,n=120):
    s=re.sub(r'\s+',' ',s).strip(); s=re.sub(r'[^\w\-(). ,]+','',s).strip(' .').replace(' ','_'); return s[:n].rstrip('_.,(')
FIG=re.compile(r'^(Fig\.|Figure|Scheme)\s*([A-Z]?\.?\d+)\s*[.:]\s*(.*)',re.S)
TAB=re.compile(r'^Table\s+([A-Z]?\.?\d+)\s*(\(continued\))?\s*[.:]?\s*(.*)',re.S)
def near(a,b,g):
    return not (a.x1<b.x0-g or b.x1<a.x0-g or a.y1<b.y0-g or b.y1<a.y0-g)
def hover(a,b):
    return min(a.x1,b.x1)-max(a.x0,b.x0)
def process(pdf,name):
    doc=pymupdf.open(pdf); od=os.path.join(OUT,name); os.makedirs(od,exist_ok=True)
    res=[]; seen={}
    for f0 in os.listdir(od):
        if f0.endswith('.png'): os.remove(os.path.join(od,f0))
    for pno,page in enumerate(doc):
        pr=page.rect
        d=page.get_text('dict')
        blocks=[]; lines=[]
        for b in d['blocks']:
            if b['type']!=0: continue
            ls=[]
            for l in b['lines']:
                t=''.join(s['text'] for s in l['spans'])
                if t.strip():
                    ls.append((R(l['bbox']),t)); lines.append((R(l['bbox']),t,l['dir']))
            if ls: blocks.append((R(b['bbox']),ls))
        # graphics
        G=[]
        for im in page.get_image_info():
            r=R(im['bbox'])&pr
            if r.width>8 and r.height>8: G.append(r)
        rules=[]
        try: drs=page.get_drawings()
        except Exception: drs=[]
        for dr in drs:
            r=R(dr['rect'])&pr
            if r.is_empty and not (r.width>0 or r.height>0): continue
            if r.width>pr.width*0.95 and r.height>pr.height*0.95: continue
            if r.height<2 and r.width>60: rules.append(r); continue
            if r.width<1 and r.height<1: continue
            G.append(r)
        caps=[]
        for br,ls in blocks:
            t0=ls[0][1].strip(); full=' '.join(x[1].strip() for x in ls)
            full=re.sub(r'(\w)- (\w)',r'\1\2',full)
            m=FIG.match(full)
            if m and re.match(r'^(Fig\.|Figure|Scheme)\s*[A-Z]?\.?\d+\s*[.:]',t0):
                pre='scheme' if m.group(1)=='Scheme' else 'fig'
                caps.append(('F',pre+m.group(2).replace('.',''),m.group(3),br)); continue
            m=TAB.match(full)
            if m and re.match(r'^Table\s+[A-Z]?\.?\d+\s*(\(continued\))?\s*[.:]?\s*$',t0):
                caps.append(('T','tab'+m.group(1).replace('.','')+('_continued' if m.group(2) else ''),m.group(3),br))
        capr=[c[3] for c in caps]
        body=[lr for lr,t,_d in lines if lr.width>140 and len(t.split())>=5 and not any(lr.intersects(c) for c in capr)]
        tregs=[]
        for kind,key,cap,cr in sorted(caps,key=lambda c:c[0]!='T'):
            reg=None; how=''
            if kind=='F':
                # barrier: lowest other caption above this one with horizontal overlap
                top=pr.y0+30
                for o in capr:
                    if o is not cr and o.y1<=cr.y0 and hover(o,cr)>0: top=max(top,o.y1)
                for t in tregs:
                    if t.y0<cr.y0 and hover(t,cr)>0: top=max(top,min(t.y1,cr.y0-30))
                cand=[g for g in G if g.y0>=top-2 and g.y1<=cr.y0+6 and not any(g.intersects(t) for t in tregs)]
                figcaps=[c[3] for c in caps if c[0]=='F' and c[3] is not cr and hover(c[3],cr)<=0]
                def foreign(g):
                    if hover(g,cr)>0: return False
                    return any(hover(g,o)>0.5*g.width and g.y1<=o.y0+6 and g.x0>=o.x0-60 and g.x1<=o.x1+60 for o in figcaps)
                cand=[g for g in cand if not foreign(g)]
                seedzone=R(cr.x0-5,cr.y0-60,cr.x1+5,cr.y0+6)
                cl=[g for g in cand if g.intersects(seedzone) or (g.y1>cr.y0-60 and hover(g,cr)>-40)]
                rest=[g for g in cand if g not in cl]
                if cl:
                    reg=R(cl[0])
                    for g in cl: reg|=g
                    def blocked(a,b):
                        u=a|b
                        if a.y1<=b.y0: band=R(u.x0,a.y1,u.x1,b.y0)
                        elif b.y1<=a.y0: band=R(u.x0,b.y1,u.x1,a.y0)
                        elif a.x1<=b.x0: band=R(a.x1,u.y0,b.x0,u.y1)
                        elif b.x1<=a.x0: band=R(b.x1,u.y0,a.x0,u.y1)
                        else: return False
                        for lr in body:
                            c=lr&band
                            if not c.is_empty and c.width>60 and c.height>3: return True
                        return False
                    ch=True
                    while ch:
                        ch=False
                        for g in rest[:]:
                            ok=near(reg,g,14)
                            if not ok:
                                vgap=max(reg.y0-g.y1,g.y0-reg.y1); hgap=max(reg.x0-g.x1,g.x0-reg.x1)
                                if hover(g,reg)>-20 and vgap<70: ok=not blocked(g,reg)
                                elif min(g.y1,reg.y1)-max(g.y0,reg.y0)>0 and hgap<45: ok=not blocked(g,reg)
                            if ok: reg|=g; rest.remove(g); ch=True
                    for _ in range(3):
                        for lr,t,_d in lines:
                            if lr.y1<=cr.y0+1 and lr.y0>=top-2 and not reg.contains(lr) and not any(lr.intersects(t) for t in tregs):
                                if near(reg,lr,5) and (lr.width<reg.width*0.9 or lr.intersects(reg)): reg|=lr
                                elif lr.width<140 and lr.y0>=reg.y1-2 and hover(lr,reg)>0: reg|=lr
                    how='graphics'
                if reg is None or reg.height<25 or reg.width<25:
                    # fallback: space between caption and nearest text block above
                    y=top
                    for br,ls in blocks:
                        if br.y1<=cr.y0-1 and hover(br,cr)>0 and br.width>cr.width*0.5 and len(ls)>=2: y=max(y,br.y1)
                    reg=R(cr.x0,y+2,cr.x1,cr.y0-2); how='fallback'
            else:
                below=[r for r in rules if r.y0>=cr.y0-2 and hover(r,cr)>-5]
                bottom=pr.y1-30
                for o in capr:
                    if o is not cr and o.y0>=cr.y1 and hover(o,cr)>0: bottom=min(bottom,o.y0)
                below=sorted([r for r in below if r.y1<=bottom],key=lambda r:r.y0)
                if below:
                    f=below[0]
                    same=[r for r in below if abs(r.x0-f.x0)<4 and abs(r.x1-f.x1)<4] or [f]
                    if len(same)<2: same=[r for r in below if hover(r,f)>0.5*min(r.width,f.width)]
                    reg=R(min(cr.x0,f.x0),cr.y0,max(cr.x1,f.x1),same[-1].y1)
                    for r in same: reg|=r
                    # footnote lines directly under last rule
                    how='rules%d'%len(same)
                else:
                    y=bottom
                    reg=R(cr.x0,cr.y0,cr.x1,min(bottom,cr.y1+200)); how='fallback'
            rpage=page
            if kind=='F' and how=='fallback' and cr.y0<90 and pno>0:
                pp=doc[pno-1]; u=None
                for im in pp.get_image_info():
                    r=R(im['bbox'])&pp.rect
                    if r.width>8 and r.height>8: u=r if u is None else u|r
                for dr in pp.get_drawings():
                    r=R(dr['rect'])&pp.rect
                    if r.width>pp.rect.width*0.95 and r.height>pp.rect.height*0.95: continue
                    if r.y0<45 or (r.width<1 and r.height<1): continue
                    u=r if u is None else u|r
                if u is not None and u.height>80:
                    for b in pp.get_text('blocks'):
                        br=R(b[:4])
                        if br.y0>45 and br.width<140 and near(u,br,8): u|=br
                    reg=u; rpage=pp; how='prevpage'
            if kind=='T': tregs.append(R(reg))
            reg=(reg+(-4,-4,4,4))&pr
            if reg.is_empty or reg.height<10: res.append((key,pno+1,'EMPTY',cap)); continue
            k=key
            if k in seen: seen[k]+=1; k=f'{key}-{seen[key]}'
            else: seen[k]=1
            fn=f'{k}_{clean(cap)}.png'
            rpage.get_pixmap(clip=reg,dpi=200).save(os.path.join(od,fn))
            res.append((k,pno+1,how,cap,[round(v) for v in reg],fn))
            page.draw_rect(reg,color=(1,0,0) if kind=='F' else (0,0,1),width=1.5)
            page.insert_text((reg.x0+2,reg.y0+10),k,color=(1,0,0),fontsize=9)
        if caps:
            page.get_pixmap(dpi=50).save(os.path.join(DBG,f'{name}_p{pno+1:02d}.png'))
    return res
allr={}
for f in sorted(os.listdir(PAPER)):
    if not f.endswith('.pdf') or '(1)' in f: continue
    if f.startswith('1-s2.0-'): name=PII[f.split('-')[2]]
    elif f.startswith('10.1016'): name=f[:-4]
    else: continue
    if len(sys.argv)>1 and sys.argv[1] not in name: continue
    r=process(os.path.join(PAPER,f),name); allr[name]=r
    figs=[x[0] for x in r if x[0].startswith(('fig','scheme'))]; tabs=[x[0] for x in r if x[0].startswith('tab')]
    fb=[x[0] for x in r if x[2] in('fallback','EMPTY')]
    print(name,'figs',len(figs),'tabs',len(tabs),'fallback',fb,flush=True)
    print('   ',' '.join(x[0] for x in r))
json.dump(allr,open(os.path.join(DBG,'result.json'),'w'),indent=1)
