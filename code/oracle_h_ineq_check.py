import numpy as np
d=np.load('electricity_data/elec_components.npz'); shape=d['shape100']; pool=d['innov100']; P=len(shape)
print("真实新息: sd=%.3f 偏度=%.3f 峰度=%.3f"%(pool.std(), ((pool-pool.mean())**3).mean()/pool.std()**3, ((pool-pool.mean())**4).mean()/pool.std()**4-3))
def chirp_phase(p0,r,q,n): return 2*np.pi*np.cumsum(1/(p0*(1+r*(np.arange(n)/n)**q)))
def real_shape(u): return np.interp(np.mod(u,1)*P,np.arange(P),shape)
def design(ph,H): return np.column_stack([np.ones(n),np.arange(n)]+[x for h in range(1,H+1) for x in (np.sin(h*ph),np.cos(h*ph))])

def run(n,sig=1.0,gauss=True,B=400):
    p0=min(24,n//2 if n<48 else 24); r=.5; q=2; nfold=5
    ph=chirp_phase(p0,r,q,n); s=real_shape(ph/2/np.pi)
    Hmax=min(5,p0//2); Hs=list(range(1,Hmax+1)); M=len(Hs)
    fold_id=np.floor(np.arange(n)*nfold/n).astype(int)
    Ds={H:design(ph,H) for H in Hs}
    PH={H:Ds[H]@np.linalg.solve(Ds[H].T@Ds[H],Ds[H].T) for H in Hs}
    def pr(H): return (1/n)*np.sum(((np.eye(n)-PH[H])@s)**2)+sig**2*(2+2*H)/n
    def cv(y):
        sc={}
        for H in Hs:
            rss=0
            for f in range(nfold):
                tr=fold_id!=f; va=fold_id==f
                b,*_=np.linalg.lstsq(Ds[H][tr],y[tr],rcond=None)
                rss+=np.sum((y[va]-Ds[H][va]@b)**2)
            sc[H]=rss
        return min(sc,key=sc.get)
    rp={H:pr(H) for H in Hs}; Hstar=min(rp,key=rp.get)
    ex=[]
    for _ in range(B):
        eps=sig*np.random.randn(n) if gauss else np.random.choice(pool,n)
        Hh=cv(s+eps); ex.append(pr(Hh)-rp[Hstar])
    ex=np.array(ex)
    # high-prob penalty with log(1/delta), delta=.05
    pen_hp=sig**2/n*((2+2*Hmax)+np.log(M)+2*np.log(1/.05))
    print(f"n={n} {'gauss' if gauss else 'bootstrap'}: mean ex={ex.mean():.5f} p95 ex={np.quantile(ex,.95):.5f} hp penalty={pen_hp:.5f} p95 holds:{np.quantile(ex,.95)<=pen_hp}")

for n in [200,500,1000,2000]: run(n,gauss=True)
print()
for n in [500,1000,2000]: run(n,gauss=False)
