from arch import *
import time,csv
torch.set_num_threads(4)
torch.manual_seed(42)
def data(name):
    d=np.load(name+'.npz')
    return torch.tensor(d['target'][:,None],dtype=torch.float32),torch.tensor(d['process'])
def dose(net,x):
    # Fixed inverse nominal drift and target skip in logit space
    prior=F.pad(x,(2,2,2,2))[:,:,1:81,4:84]
    return 4*torch.sigmoid(net(x)+3.2*prior-1)
def kernel(s):
    i=torch.arange(80)
    dist=(i[:,None]-i).abs()
    sig=2*s[:,None,None]
    r=(4*sig).ceil()
    k=torch.exp(-.5*(dist/sig)**2)*(dist<=r)
    j=torch.arange(-110,111)
    return k/(torch.exp(-.5*(j/sig)**2)*(j.abs()<=r)).sum(-1,keepdim=True)
halo=kernel(torch.tensor([13.]))
def sim(y,p):
    k=kernel(p[:,0])
    z=y[:,0]
    a=.82*(k@z@k)+.18*(halo@z@halo)
    i=torch.arange(80)
    idx=(i[None,:,None]+5-p[:,3,None,None])*90+i+5-p[:,2,None,None]
    return (F.pad(a,(5,5,5,5)).flatten(1).gather(1,idx.long().flatten(1)).reshape(-1,1,80,80)*p[:,1,None,None,None])
if __name__=='__main__':
    x,p=data('train');v,q=data('validation')
    net=UNet()
    net.out=nn.Identity()
    # use original output shape with unbounded logits
    net.out=nn.Conv2d(8,1,1)
    nn.init.zeros_(net.out.bias)
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,30,eta_min=.0004)
    best=-1
    log=open('history.csv','w',newline='')
    wr=csv.writer(log);wr.writerow(['epoch','scale','nominal','random','mean'])
    start=time.time()
    for epoch in range(1,31):
        for ix in torch.randperm(len(x)).split(16):
            t=x[ix];y=dose(net,t)
            rand=p[ix,1+(epoch-1)%4]
            loss=.012*y.mean()
            for pp in [p[ix,0],rand]:
                e=sim(y,pp)
                soft=torch.sigmoid(12*(e-1))
                loss=loss+1-((2*(soft*t).sum((1,2,3))+1)/((soft+t).sum((1,2,3))+1)).mean()+.12*((e-1.45*t)**2).mean()
            opt.zero_grad();loss.backward();opt.step()
        sched.step()
        with torch.no_grad():
            y=dose(net,v)
            for scale in [.9,1.,1.1,1.2]:
                d=(scale*y).clamp(0,4)
                scores=[]
                for pp in q.unbind(1):
                    m=sim(d,pp)>=1
                    scores.append(((m*v).sum((1,2,3))/(m|v.bool()).sum((1,2,3))).mean().item())
                n=scores[0];r=np.mean(scores[1:]).item();score=(n+r)/2
                wr.writerow([epoch,scale,n,r,score])
                if score>best:
                    best=score
                    torch.save(dict(state=net.state_dict(),scale=scale,epoch=epoch,score=best),'best.pt')
        log.flush();print(epoch,round(best,5),round(time.time()-start,1),flush=True)

