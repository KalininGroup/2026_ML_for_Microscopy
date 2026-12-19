"""Independently verify the greedy decision against direct PyTorch policy tensors."""
from pathlib import Path
import numpy as np, torch, os, json
from torch.nn.functional import linear
torch.set_num_threads(1)
here=Path(__file__).resolve().parent
src=Path(os.environ['PPO_SOURCE'])
root=Path(os.environ['NATIVE_WORK'])/'ppo-private'
stats=[]
for r in json.loads((here/'raw.json').read_text()):
    i,s=r['fold'],r['seed']
    ckpt=src/'cv5_plain47_64_64_32'/('seed%d'%s)/('fold%d'%i)/'policy_state_dict.pt'
    state=torch.load(ckpt,map_location='cpu',weights_only=True)
    with np.load(root/('check_f%ds%d.npz'%(i,s)))as data:
        z=torch.from_numpy(data['x'])
        for layer in ['mlp_extractor.policy_net.0','mlp_extractor.policy_net.2','mlp_extractor.policy_net.4']:
            z=torch.tanh(linear(z,state[layer+'.weight'],state[layer+'.bias']))
        pred=linear(z,state['action_net.weight'],state['action_net.bias']).argmax(1).numpy()
        stats.append(dict(fold=i,seed=s,n=len(pred),different=int(np.sum(data['y']!=pred))))
print('decisions',sum(a['n']for a in stats),'differences',sum(a['different']for a in stats))
(here/'parity.json').write_text(json.dumps(stats,indent=2))

