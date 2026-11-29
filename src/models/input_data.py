import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader

class FeatureScaler:
    def fit(self,panel,rows,cols):
        d=np.asarray(rows)//panel.n_stocks
        # Only historical input features up to the latest label-eligible train origin.
        latest=int(d.max())
        values=panel.x[:latest+1,:,cols].astype(np.float64)
        self.mean=values.mean(axis=(0,1)).astype(np.float32)
        self.std=np.maximum(values.std(axis=(0,1)),1e-5).astype(np.float32)
        return self
    def transform(self,x):
        return np.clip((x-self.mean)/self.std,-15,15).astype(np.float32)

class HistoryDataset(Dataset):
    def __init__(self,panel,rows,horizon,window,cols,scaler,stockmixer=False,y_norm=None):
        self.panel=panel
        self.rows=np.asarray(rows,dtype=np.int64)
        self.h=int(horizon);self.w=int(window)
        self.cols=np.asarray(cols,dtype=int)
        self.scaler=scaler;self.stockmixer=stockmixer
        self.y_norm=y_norm if y_norm is not None else (0.,1.)
        self.offset=np.arange(self.w-1,-1,-1,dtype=np.int64)
        if stockmixer:
            origins, counts=np.unique(self.rows//panel.n_stocks,return_counts=True)
            if (counts!=panel.n_stocks).any():raise ValueError('StockMixer requires complete synchronized stock panels')
            self.origins=origins
    def __len__(self):
        return len(self.origins) if self.stockmixer else len(self.rows)
    def __getitem__(self,index):
        if self.stockmixer:
            d=int(self.origins[index]);seq=self.panel.x[d-self.offset,:,:][:,:,self.cols]
            seq=np.transpose(seq,(1,0,2))
            seq=self.scaler.transform(seq)
            y=(100*(self.panel.prices[d+self.h,:]/self.panel.prices[d,:]-1)).astype(np.float32)
            yn=(y-self.y_norm[0])/self.y_norm[1]
            return torch.from_numpy(seq),torch.from_numpy(seq[:,-1,:].copy()),torch.from_numpy(yn)
        row=int(self.rows[index]);d,sid=divmod(row,self.panel.n_stocks)
        seq=self.panel.x[d-self.offset,sid,:][:,self.cols]
        seq=self.scaler.transform(seq)
        onehot=np.zeros(self.panel.n_stocks,dtype=np.float32);onehot[sid]=1.
        y=float(100*(self.panel.prices[d+self.h,sid]/self.panel.prices[d,sid]-1))
        yn=np.float32((y-self.y_norm[0])/self.y_norm[1])
        return torch.from_numpy(seq),torch.from_numpy(seq[-1,:].copy()),torch.from_numpy(onehot),torch.tensor(yn)

def loader(ds,batch,shuffle,device):
    return DataLoader(ds,batch_size=int(batch),shuffle=shuffle,num_workers=0,
        pin_memory=(str(device).startswith('cuda')))
