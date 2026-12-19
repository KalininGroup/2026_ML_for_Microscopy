import torch
from torch import nn
import torch.nn.functional as F
SAMPLES=sorted(['Au_on_holey_carbon','MgO_cubes_on_lacey','MgO_small_cubes','FeOx_core_shell','nanotubes_on_lacey','needles_on_holey','Ag_nanoprisms','MgO_Au_ZnO_powder','Si_wedge_dislocations','SrTiO3_ion_milled','Si_bicrystal_glued','aSiN_membrane','aC_nanocrystalline','metallic_glass','HEA_film','Si3N4_ceramic_IGF','steel_P_segregation'])
class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.codes=nn.Embedding(len(SAMPLES),5)
        self.start=nn.Conv2d(12,24,3,padding=1)
        self.layers=nn.ModuleList(nn.Conv2d(24,24,3,padding=d,dilation=d) for d in (1,2,4,8,2))
        self.end=nn.Conv2d(24,1,1)
        nn.init.zeros_(self.end.weight);nn.init.zeros_(self.end.bias)
    def forward(self,x,ids):
        meso,thick,cls,df=x.split(1,dim=1)
        channels=[(meso-1)*4,(thick/50).clamp(0,6), (df+67)/22, cls==2,cls==4,cls>=5,cls==1]
        z=torch.cat([*channels,self.codes(ids)[:,:,None,None].expand(-1,-1,*cls.shape[-2:])],dim=1)
        z=F.silu(self.start(z.contiguous(memory_format=torch.channels_last)))
        for layer in self.layers:z=z+0.5*F.silu(layer(z))
        return 0.18*self.end(z)
