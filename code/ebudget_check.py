import numpy as np
from scipy import stats
d=np.load('electricity_data/elec_components.npz'); shape=d['shape100']; P=len(shape)
def chirp_phase(p0,r,q,n):
    t=np.arange(n); return 2*np.pi*np.cumsum(1/(p0*(1+r*(t/n)**q)))
def real_shape(u):
    return np.interp(np.mod(u,1)*P,np.arange(P),shape)
def bias_residual(p0,H,n=1000,r=.5,q=2):
    ph=chirp_phase(p0,r,q,n); s=real_shape(ph/2/np.pi)
    cols=[np.ones(n)]+[x for h in range(1,H+1) for x in (np.sin(h*ph),np.cos(h*ph))]
    D=np.column_stack(cols); beta,*_=np.linalg.lstsq(D,s,rcond=None)
    delta=s-D@beta; return delta/delta.std(), ph
nu=996; z=stats.t.ppf(.975,nu); c=z/np.sqrt(nu+z**2)
print(f"critical c={c:.4f}")
periods=[12,15,24,30,45]
print("\n=== fraction of cross-node lagged |b| below critical, by H ===")
for H in range(1,6):
    res={p:bias_residual(p,H) for p in periods}
    vals=[]
    for i,px in enumerate(periods):
        for py in periods[i+1:]:
            dx,_=res[px]; dy,_=res[py]
            for tau in (0,1,2):
                vals.append(abs(np.mean(dx[tau:]*dy[:len(dx)-tau])))
    vals=np.array(vals)
    print(f"H={H}: median|b|={np.median(vals):.4f} fraction below c={np.mean(vals<c):.2f}")

# effect of conditioning set M_Z: condition on own lag + a third node
print("\n=== after conditioning (M_Z projects off own lag and third node), H=3 ===")
res={p:bias_residual(p,3) for p in periods}
def Mz(x,conds):
    C=np.column_stack([np.ones(len(x))]+conds)
    return x-C@np.linalg.lstsq(C,x,rcond=None)[0]
cnt=0; tot=0
for i,px in enumerate(periods):
    for py in periods[i+1:]:
        dx,phx=res[px]; dy,phy=res[py]
        # condition on own lag1 of Y and lag1 of X
        cX=[dx[:-1]]; cY=[dy[:-1]]
        rx=Mz(dx[1:],[np.ones(len(dx)-1),dx[:-1]])
        ry=Mz(dy[1:],[np.ones(len(dy)-1),dy[:-1]])
        b=abs(np.mean(rx*ry)/(rx.std()*ry.std())); tot+=1
        if b<c: cnt+=1
print(f"after own-lag conditioning: median check, fraction below c={cnt/tot:.2f}")
