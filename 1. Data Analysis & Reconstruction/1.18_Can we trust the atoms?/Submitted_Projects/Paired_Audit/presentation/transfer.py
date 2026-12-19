"""Central Wei crops for transfer, fixed before inspecting scores."""
from .art import *
def main():
    info={}
    for iid,name,pm in [('wei-0000','SrTiO3',15.77),('wei-0271','GaAs',5.40),('wei-0294','WS2 monolayer',7.89)]:
        row=index('wei')[iid]
        assert math.isclose(1000*float(row['pixel_size_nm']),pm)
        arr,xy=read_sample(DATA/'wei',row)
        x,y=(arr.shape[1]-192)//2,(arr.shape[0]-192)//2
        assert min(x,y)>=0
        lo,hi=np.percentile(arr,[1,99])
        field=((arr-lo)/(hi-lo))[y:y+192,x:x+192]
        backdrop(field).resize((576,576),Image.Resampling.NEAREST).save(FIG/(iid+'.png'))
        info[iid]=dict(material=name,pm_px=pm,crop=[x,y,192,192],source='doi:10.18126/E73H-3W6N')
    (FIG/'wei-crops.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)
if __name__=='__main__':main()
