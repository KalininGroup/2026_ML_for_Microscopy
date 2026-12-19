import numpy as np
from PIL import Image, ImageDraw, ImageFont
E=np.load('../3DStack13-1-exp.npy')[...,0].astype(float)
L=np.load('../coords_corrected.npy',allow_pickle=True)[()]
f=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',30)
fr=[]
for n in range(50):
    import cv2; im=cv2.GaussianBlur(E[n],(0,0),1.2); lo,hi=np.percentile(im,[1,99.7]); g=np.clip((im-lo)/(hi-lo)*255,0,255).astype(np.uint8)
    I=Image.fromarray(g).convert('RGB').resize((560,560),Image.BICUBIC); d=ImageDraw.Draw(I); s=560/512
    for y,x,c in L[n]:
        if c==1: d.ellipse([x*s-13,y*s-13,x*s+13,y*s+13],outline=(255,140,26),width=3)
    d.rectangle([20,524,20+140,531],fill='white'); d.text((90,500),'2 nm',font=f,fill='white',anchor='mm')
    d.rectangle([400,505,548,548],fill=(0,0,0)); d.text((538,527),f'{n*33.5/60:4.1f} min',font=f,fill='white',anchor='rm')
    fr.append(I.quantize(colors=48,method=Image.Quantize.MEDIANCUT))
fr[0].save('v2_stem_movie.gif',save_all=True,append_images=fr[1:],duration=180,loop=0)
