for i in range(3):
    t=time.time(); shot("t%d"%i); print("shot s", time.time()-t); S.wait(2)
