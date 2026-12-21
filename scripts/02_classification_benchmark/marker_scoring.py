from __future__ import annotations
import numpy as np

EPS=1e-12

def group_genotype_stats(X: np.ndarray, y: np.ndarray, classes: np.ndarray):
    """Return n_called, alt-frequency, observed heterozygosity, genotype probabilities.
    X is n_samples x n_variants with 0/1/2 and NaN.
    """
    k=len(classes); m=X.shape[1]
    n=np.zeros((k,m),np.float64); p=np.zeros((k,m),np.float64)
    h=np.zeros((k,m),np.float64); gp=np.zeros((k,3,m),np.float64)
    for i,c in enumerate(classes):
        z=X[y==c]
        called=np.isfinite(z)
        ni=called.sum(axis=0).astype(np.float64)
        n[i]=ni
        ac=np.nansum(z,axis=0,dtype=np.float64)
        p[i]=np.divide(ac,2*ni,out=np.zeros(m),where=ni>0)
        h[i]=np.divide(np.nansum(z==1,axis=0),ni,out=np.zeros(m),where=ni>0)
        # Jeffreys smoothing for genotype probabilities
        for g in range(3):
            cnt=np.nansum(z==g,axis=0,dtype=np.float64)
            gp[i,g]=(cnt+0.5)/(ni+1.5)
    return n,p,h,gp

def global_wc_fst(X: np.ndarray, y: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Per-variant Weir-Cockerham theta for multiple populations."""
    n,p,h,_=group_genotype_stats(X,y,classes)
    r=float(len(classes))
    total=n.sum(axis=0)
    valid=(n>0).sum(axis=0)>=2
    nbar=n.mean(axis=0)
    pbar=np.divide((n*p).sum(axis=0),total,out=np.zeros_like(total),where=total>0)
    hbar=np.divide((n*h).sum(axis=0),total,out=np.zeros_like(total),where=total>0)
    s2_num=(n*(p-pbar[None,:])**2).sum(axis=0)
    s2=np.divide(s2_num,(r-1.0)*nbar,out=np.zeros_like(nbar),where=nbar>0)
    nc_num=total-np.divide((n*n).sum(axis=0),total,out=np.zeros_like(total),where=total>0)
    nc=nc_num/(r-1.0)
    nbm1=nbar-1.0
    term=pbar*(1-pbar)-((r-1.0)/r)*s2-hbar/4.0
    a=np.divide(nbar,nc,out=np.zeros_like(nbar),where=nc>0) * (
       s2-np.divide(term,nbm1,out=np.zeros_like(term),where=nbm1>0))
    b=np.divide(nbar,nbm1,out=np.zeros_like(nbar),where=nbm1>0) * (
       pbar*(1-pbar)-((r-1.0)/r)*s2-
       np.divide((2*nbar-1)*hbar,4*nbar,out=np.zeros_like(hbar),where=nbar>0))
    c=hbar/2.0
    den=a+b+c
    theta=np.divide(a,den,out=np.full_like(a,np.nan),where=np.abs(den)>EPS)
    theta[~valid]=np.nan
    return theta

def informativeness_equal_prior(X: np.ndarray, y: np.ndarray, classes: np.ndarray) -> np.ndarray:
    _,p,_,_=group_genotype_stats(X,y,classes)
    p=np.clip(p,EPS,1-EPS)
    pbar=p.mean(axis=0)
    hbar=-(pbar*np.log(pbar)+(1-pbar)*np.log(1-pbar))
    hwithin=-(p*np.log(p)+(1-p)*np.log(1-p)).mean(axis=0)
    return hbar-hwithin

def balanced_genotype_mi(X: np.ndarray, y: np.ndarray, classes: np.ndarray) -> np.ndarray:
    _,_,_,gp=group_genotype_stats(X,y,classes)
    pg=gp.mean(axis=0) # 3 x variants
    ratio=np.divide(gp,pg[None,:,:],out=np.ones_like(gp),where=pg[None,:,:]>EPS)
    return np.mean(np.sum(gp*np.log(np.clip(ratio,EPS,None)),axis=1),axis=0)

def ovr_afcontrast(X: np.ndarray, y: np.ndarray, classes: np.ndarray,
                   focus_callrate: float=.8, rest_callrate: float=.99):
    n_samples=X.shape[0]; m=X.shape[1]; k=len(classes)
    out=np.full((k,m),np.nan,np.float64)
    topbreed=np.empty(m,dtype=object); maxscore=np.full(m,-np.inf)
    for i,c in enumerate(classes):
        f=(y==c); r=~f
        xf=X[f]; xr=X[r]
        nf=np.isfinite(xf).sum(axis=0).astype(np.float64)
        nr=np.isfinite(xr).sum(axis=0).astype(np.float64)
        acf=np.nansum(xf,axis=0,dtype=np.float64)
        acr=np.nansum(xr,axis=0,dtype=np.float64)
        pf=(acf+0.5)/(2*nf+1.0)
        pr=(acr+0.5)/(2*nr+1.0)
        mm=(pf+pr)/2.0
        s=(pf-pr)**2/(4*mm*(1-mm)+1e-12)
        ok=(nf/max(1,f.sum())>=focus_callrate)&(nr/max(1,r.sum())>=rest_callrate)
        s[~ok]=np.nan
        out[i]=s
        better=np.isfinite(s)&(s>maxscore)
        maxscore[better]=s[better]; topbreed[better]=c
    return out,maxscore,topbreed

def pca_weight_score(X: np.ndarray, pcs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    means=np.nanmean(X,axis=0)
    X=np.where(np.isnan(X),means,X).astype(np.float64)
    X-=X.mean(axis=0)
    sd=X.std(axis=0,ddof=1)
    valid=sd>1e-12
    X[:,valid]/=sd[valid]
    P=pcs.astype(np.float64)
    P-=P.mean(axis=0)
    ps=P.std(axis=0,ddof=1)
    ps=np.where(ps>1e-12,ps,1.0)
    P/=ps
    cor=(X.T@P)/max(1,X.shape[0]-1)
    score=(cor*cor)@weights
    score[~valid]=np.nan
    return score


def random_selector_scores(n_variants: int, seed: int) -> np.ndarray:
    """Uniform random ranking scores for the Random marker-selection baseline."""
    rng = np.random.default_rng(int(seed))
    return rng.random(int(n_variants))
