"""Terminal decision for recorded SEM-FASTGym grid actions. No microscope interface."""
def finish(history,remaining):
    """History contains (relative ZXY triple, observed log multiscale score).
    Return a sequence of relative single-axis moves. [] means stop immediately.
    Reacquire after each returned move and stop on an invalid observation.
    """
    if not history or not isinstance(remaining,int) or remaining<0:raise ValueError('history or remaining budget')
    current,value=history[-1]
    target,peak=max(history,key=lambda item:item[1])
    if not peak>value:return []
    gap=[q-p for p,q in zip(current,target,strict=True)]
    if len(gap)!=3:raise ValueError('expected three axes')
    if sum((abs(n)+1)//2 for n in gap)>remaining:return []
    moves=[]
    for i,n in enumerate(gap):
        while n:
            step=min(2,max(-2,n))
            moves.append(tuple(step if j==i else 0 for j in range(3)))
            n-=step
    return moves

