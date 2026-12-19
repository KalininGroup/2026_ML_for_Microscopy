import os, sys, time
t = time.time()
n = int(sys.argv[1])
paths = sys.argv[2:]
while time.time() - t < n and not all(os.path.exists(p) for p in paths):
    time.sleep(2)
print("waited %.0fs" % (time.time() - t), [os.path.exists(p) for p in paths])
