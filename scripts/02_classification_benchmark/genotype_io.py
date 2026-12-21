
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

def read_fam(prefix: str|Path) -> pd.DataFrame:
    return pd.read_csv(str(prefix)+".fam", sep=r"\s+", header=None,
                       names=["FID","IID","father","mother","sex","phenotype"],
                       dtype={"FID":str,"IID":str})

def read_bim(prefix: str|Path) -> pd.DataFrame:
    return pd.read_csv(str(prefix)+".bim", sep=r"\s+", header=None,
                       names=["CHR","SNP","CM","POS","A1","A2"],
                       dtype={"CHR":str,"SNP":str,"POS":np.int64,"A1":str,"A2":str})

class NativeBedReader:
    """Self-contained reader for SNP-major PLINK 1 binary BED files.

    PLINK two-bit codes are decoded as dosage of BIM A2:
      00 -> 0, 01 -> missing, 10 -> 1, 11 -> 2.
    All feature scores used here are invariant to allele reversal, and the same
    orientation is used for training and prediction.
    """
    def __init__(self, bed_path: str|Path, n_samples: int, n_variants: int):
        self.path=Path(bed_path);self.n_samples=int(n_samples);self.n_variants=int(n_variants)
        with self.path.open("rb") as fh:
            header=fh.read(3)
        if header!=bytes([0x6c,0x1b,0x01]):
            raise ValueError(f"{self.path} is not SNP-major PLINK BED (header={header!r})")
        self.bytes_per_variant=(self.n_samples+3)//4
        expected=3+self.n_variants*self.bytes_per_variant
        actual=self.path.stat().st_size
        if actual!=expected:
            raise ValueError(f"BED size mismatch: expected {expected}, found {actual}")
        self.raw=np.memmap(self.path,dtype=np.uint8,mode="r",offset=3,
                           shape=(self.n_variants,self.bytes_per_variant))
        byte=np.arange(256,dtype=np.uint8)[:,None]
        shifts=np.array([0,2,4,6],dtype=np.uint8)[None,:]
        code=(byte>>shifts)&3
        mapping=np.array([0.0,np.nan,1.0,2.0],dtype=np.float32)
        self.lookup=mapping[code]
    def read(self,sample_idx=None,variant_idx=None,dtype=np.float32):
        if sample_idx is None: sample_idx=np.arange(self.n_samples,dtype=np.int64)
        else: sample_idx=np.asarray(sample_idx,dtype=np.int64)
        if variant_idx is None: variant_idx=np.arange(self.n_variants,dtype=np.int64)
        else: variant_idx=np.asarray(variant_idx,dtype=np.int64)
        if sample_idx.size and (sample_idx.min()<0 or sample_idx.max()>=self.n_samples):
            raise IndexError("sample index out of range")
        if variant_idx.size and (variant_idx.min()<0 or variant_idx.max()>=self.n_variants):
            raise IndexError("variant index out of range")
        packed=np.asarray(self.raw[variant_idx])
        # variants x packed-bytes x four genotypes
        decoded=self.lookup[packed].reshape(len(variant_idx),-1)[:,:self.n_samples]
        out=decoded[:,sample_idx].T
        return np.asarray(out,dtype=dtype)

class BedMatrix:
    def __init__(self,prefix: str|Path):
        self.prefix=str(prefix)
        self.fam=read_fam(prefix);self.bim=read_bim(prefix)
        self.bed=NativeBedReader(str(prefix)+".bed",len(self.fam),len(self.bim))
        self.sample_to_index={x:i for i,x in enumerate(self.fam.IID)}
        self.snp_to_index=None
    def sample_indices(self,iids):
        iids=list(map(str,iids))
        missing=[x for x in iids if x not in self.sample_to_index]
        if missing:raise KeyError(f"{len(missing)} IID not found; examples: {missing[:5]}")
        return np.array([self.sample_to_index[x] for x in iids],dtype=np.int64)
    def variant_indices(self,snps):
        snps=list(map(str,snps))
        if self.snp_to_index is None:self.snp_to_index={x:i for i,x in enumerate(self.bim.SNP)}
        missing=[x for x in snps if x not in self.snp_to_index]
        if missing:raise KeyError(f"{len(missing)} SNP not found; examples: {missing[:5]}")
        return np.array([self.snp_to_index[x] for x in snps],dtype=np.int64)
    def read(self,sample_idx=None,variant_idx=None,dtype=np.float32):
        return self.bed.read(sample_idx,variant_idx,dtype)

def impute_train_mean(X_train: np.ndarray,X_test: np.ndarray|None=None):
    means=np.nanmean(X_train,axis=0)
    means=np.where(np.isfinite(means),means,0.0).astype(np.float32)
    Xt=np.where(np.isnan(X_train),means,X_train).astype(np.float32,copy=False)
    if X_test is None:return Xt,means
    Xv=np.where(np.isnan(X_test),means,X_test).astype(np.float32,copy=False)
    return Xt,Xv,means

def standardize_train(X_train: np.ndarray,X_test: np.ndarray|None=None):
    mean=X_train.mean(axis=0,dtype=np.float64).astype(np.float32)
    std=X_train.std(axis=0,dtype=np.float64).astype(np.float32)
    std=np.where(std>1e-8,std,1.0).astype(np.float32)
    Xt=((X_train-mean)/std).astype(np.float32)
    if X_test is None:return Xt,mean,std
    Xv=((X_test-mean)/std).astype(np.float32)
    return Xt,Xv,mean,std
