from evaluate import *
import twinlitho_workflows as v
from scipy.ndimage import gaussian_filter
ck=torch.load('best.pt',weights_only=True,map_location='cpu')
net=UNet();net.load_state_dict(ck['state']);net.eval()
with open('trade/dot_check.csv','w',newline='') as file,torch.inference_mode():
    w=csv.writer(file);w.writerow(['seed','before','after','dose_before','dose_after','triggered'])
    for i in range(1200,1232):
        s=v.Settings.preset(family='dots',seed=i);t=v.layout('dots',i)
        x=predict(net,t,ck['scale']);d=np.where(x>=.25,np.minimum(4,1.04*x),0.)
        init=v.run('drive',s,target=t,dose=d);b=init['scores'][1]
        trigger=np.max(init['exposure'])<1
        z=b
        if trigger:
            a=d+11.25*gaussian_filter(v.shift(t,-s.dx,-s.dy),3)
            lo,hi=0,4
            for _ in range(30):
                mid=(lo+hi)/2
                plan=np.minimum(4,a*mid)
                if plan.mean()>d.mean() or np.floor(plan*7.5+.5).mean()/7.5>b[-1]+1e-10:hi=mid
                else:lo=mid
            z=v.run('drive',s,target=t,dose=np.minimum(4,a*lo))['scores'][1]
            assert z[-1]<=b[-1]+1e-8
        w.writerow([i,b[0],z[0],b[-1],z[-1],int(trigger)])
