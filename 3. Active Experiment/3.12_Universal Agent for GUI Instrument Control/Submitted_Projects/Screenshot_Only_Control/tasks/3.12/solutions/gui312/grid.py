import sys
from PIL import Image
fs=sys.argv[2:]; out=sys.argv[1]
ims=[Image.open(f).resize((800,500)) for f in fs]
c=Image.new('RGB',(1600,500*((len(ims)+1)//2))); [c.paste(im,((i%2)*800,(i//2)*500)) for i,im in enumerate(ims)]; c.save(out)
