import sys; sys.argv=["x"]
import train as T
U=T.unlabelled(); print(len(U))
for f in T.FOLDS: print(f, len(T.allowed(U,f)), T.allowed(U,f))
