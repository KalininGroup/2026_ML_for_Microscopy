from twinlitho import *
families=('lines','dots','rings')
twin=TwinLitho(Process(dx=2,dy=-1))
r=np.random.default_rng(427)
def build(seeds,name):
    x=[];y=[];params=[];ids=[]
    for f in families:
        for i in seeds:
            t=geometry(f,i)
            d=twin.inverse(t)[0]
            x.append(t);y.append(d);ids.append(f+'_'+str(i))
            params.append([[1.1,1,2,-1]]+[[r.uniform(.85,1.45),r.uniform(.82,1.18),r.integers(0,5),r.integers(-3,2)] for _ in range(4)])
    np.savez_compressed(name,target=np.uint8(x),dose=np.float32(y),process=np.float32(params),ids=ids)
    return x,ids
val,ids=build(range(500,512),'validation')
build(range(64),'train')
