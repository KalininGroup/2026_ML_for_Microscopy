import csv,json,cv2,numpy as np,os
R='/work/pilot/'; ids=json.load(open(R+'eval/step4_overlay_sample_ids.json'))[:16]; M={r['panel_id']:r for r in csv.DictReader(open(R+'data/measurements_sam.csv'))}
C,Rr,W,H=2,4,1100,330
for s in range(0,16,8):
    sheet=np.full((Rr*H,C*W,3),255,np.uint8)
    for k,pid in enumerate(ids[s:s+8]):
        f=R+f"data/step4_overlays_sam/{pid.replace(chr(47),'__')}.jpg"; r=M[pid]
        if os.path.exists(f):
            im=cv2.imread(f); sc=min((W-10)/im.shape[1],(H-30)/im.shape[0]); im=cv2.resize(im,None,fx=sc,fy=sc); x=(k%C)*W;y=(k//C)*H; sheet[y+26:y+26+im.shape[0],x+5:x+5+im.shape[1]]=im
        st={'pass':'pass','caution':'caution','hold':'hold'}[r['status']]
        cv2.putText(sheet,f"#{s+k} {r['technique']} {st} val={r.get('value_px','')[:7]} af={r.get('area_fraction')} n={r.get('n')} masks={r.get('n_masks')}",((k%C)*W+4,(k//C)*H+18),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,200),1)
    cv2.imwrite(R+f'eval/step4_overlay_sheets/sam_sheet_{s//8}.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,88])
