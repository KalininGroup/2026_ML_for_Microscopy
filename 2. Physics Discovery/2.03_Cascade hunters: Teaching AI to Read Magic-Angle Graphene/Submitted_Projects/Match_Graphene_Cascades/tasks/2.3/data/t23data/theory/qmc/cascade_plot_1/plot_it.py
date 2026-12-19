from numpy import *
import matplotlib.pyplot as plt
maps="binary"

w = loadtxt('w.dat')
nu = loadtxt('nu.dat') 
data = loadtxt('cascades_full.dat')

plt.figure(figsize=(5.5,7))
plt.contourf(w,nu,data,100,vmax=27,cmap=maps)

plt.xlabel(r'$\omega$ (meV)')
plt.ylabel(r'$\nu$')
plt.show()
