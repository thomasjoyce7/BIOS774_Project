"""Lazy, identity-joined sparse access to the existing filtered 10x matrix."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import sparse


@dataclass
class CountReference:
    path: str
    source_ids: pd.Index
    allowed_ids: pd.Index
    columns: np.ndarray
    feature_ids: np.ndarray
    feature_names: np.ndarray
    source_width: int

    @classmethod
    def open(cls,spec,ids,allowed):
        import h5py
        with h5py.File(spec.path,'r') as f:
            m=f['matrix'];shape=m['shape'][:]
            source=pd.Index(m['barcodes'].asstr()[:],name='sample_id')
            kinds=m['features/feature_type'].asstr()[:]
            columns=np.flatnonzero(kinds==('Gene Expression' if spec.count_assay=='rna' else 'Peaks'))
            feature_ids=m['features/id'].asstr()[:][columns];names=m['features/name'].asstr()[:][columns]
        if (len(shape)!=2 or shape[0]>200000 or shape[1]>100000 or len(source)!=shape[1]
            or source.has_duplicates or not ids.isin(source).all() or not len(columns) or len(set(feature_ids))!=len(feature_ids)):
            raise ValueError('Unsupported 10x shape, duplicate features/barcodes, or missing cohort cells')
        return cls(spec.path,source,allowed,columns,feature_ids,names,int(shape[0]))

    def sparse_upper_bound(self,ids):
        """Exact row-pointer bound including both assays; no count values loaded."""
        import h5py
        ids=pd.Index(np.asarray(ids,dtype=str))
        if not ids.isin(self.allowed_ids).all():raise ValueError('Count memory check outside permitted cells')
        positions=self.source_ids.get_indexer(ids)
        with h5py.File(self.path,'r') as f:ptr=f['matrix/indptr'][:]
        nnz=int(np.sum(ptr[positions+1]-ptr[positions],dtype=np.int64))
        return nnz*8+(len(ids)+1)*4

    def read(self,ids):
        import h5py
        ids=pd.Index(np.asarray(ids,dtype=str))
        if not ids.isin(self.allowed_ids).all():raise ValueError('Count access outside permitted training/validation cells')
        positions=self.source_ids.get_indexer(ids)
        if (positions<0).any() or ids.has_duplicates:raise ValueError('Unknown or duplicate requested count cells')
        order=np.argsort(positions);ordered=positions[order];blocks=[];start=0
        with h5py.File(self.path,'r') as f:
            m=f['matrix']
            while start<len(ordered):
                stop=start+1
                while stop<len(ordered) and ordered[stop]-ordered[start]<128 and ordered[stop]-ordered[stop-1]<=8:stop+=1
                lo,hi=int(ordered[start]),int(ordered[stop-1])+1
                ptr=m['indptr'][lo:hi+1];first,last=int(ptr[0]),int(ptr[-1])
                block=sparse.csr_matrix((m['data'][first:last],m['indices'][first:last],ptr-first),shape=(hi-lo,self.source_width))
                blocks.append(block[ordered[start:stop]-lo,:][:,self.columns].astype(np.float32));start=stop
        if not blocks:return sparse.csr_matrix((0,len(self.columns)),dtype=np.float32)
        x=sparse.vstack(blocks,format='csr')[np.argsort(order)]
        x.sum_duplicates();x.eliminate_zeros();x.sort_indices()
        if not np.isfinite(x.data).all() or (x.data<0).any() or not np.equal(x.data,np.floor(x.data)).all():
            raise ValueError('Counts must be finite, nonnegative integers')
        return x
