import torch
from torch import nn
from src.models.patchtst_model import PatchTSTRegressor
from src.models.stockmixer_model import StockMixerRegressor

class LSTMReturn(nn.Module):
    def __init__(self,n_features,n_stocks,hidden=64,layers=1,dropout=.1):
        super().__init__()
        self.lstm=nn.LSTM(n_features,hidden,num_layers=layers,batch_first=True,
                          dropout=dropout if layers>1 else 0.)
        self.head=nn.Sequential(nn.Linear(hidden+n_features+n_stocks,64),nn.GELU(),
                                nn.Dropout(dropout),nn.Linear(64,1))
    def forward(self,seq,static,onehot):
        _,(h,_) = self.lstm(seq)
        return self.head(torch.cat([h[-1],static,onehot],dim=-1)).squeeze(-1)

def create(name,n_features,n_stocks,window,p):
    if name=='LSTM':
        return LSTMReturn(n_features,n_stocks,hidden=int(p['hidden']),
            layers=int(p['layers']),dropout=float(p['dropout']))
    if name=='PatchTST':
        return PatchTSTRegressor(seq_len=window,n_channels=n_features,n_static=n_features,
            n_stocks=n_stocks,patch_len=int(p['patch_len']),stride=int(p['stride']),
            d_model=int(p['d_model']),n_heads=4,n_layers=int(p['layers']),
            ff_dim=2*int(p['d_model']),dropout=float(p['dropout']))
    if name=='StockMixer':
        return StockMixerRegressor(seq_len=window,n_stocks=n_stocks,n_channels=n_features,
            n_static=n_features,hidden_dim=int(p['hidden']),n_blocks=int(p['blocks']),
            dropout=float(p['dropout']))
    raise ValueError(f'Invalid neural model: {name}')
