import torch

def gradient(e):
    # Same 5 by 5 plane fit as mechanics.slope. Rows represent du/dx, du/dy, dv/dx, dv/dy.
    x=torch.arange(-2,3,dtype=e.dtype).expand(5,5)/500.
    kernel=torch.stack([x,x.T])[:,None].repeat(2,1,1,1)
    return F.conv2d(e,kernel,groups=2)


def center(x):
    return x[:,:,3:-3,3:-3]
