from train import *
x,p=data('validation')
y=torch.tensor(np.load('validation.npz')['dose'][:,None])
err=[]
for pp in p.unbind(1):
    out=sim(y,pp)
    for i,(c,g,dx,dy) in enumerate(pp.tolist()):
        ref=TwinLitho(Process(core=c,gain=g,dx=int(dx),dy=int(dy))).forward(y[i,0].numpy())
        err.append(abs(ref-out[i,0].numpy()).max())
print(len(err),max(err))
assert max(err)<1e-5
