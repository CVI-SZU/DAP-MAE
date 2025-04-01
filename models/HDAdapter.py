from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import copy

class HDomainAdapter(nn.Module):

    def __init__(self, input_dim, output_dim, bn,activation,mode):
        super().__init__()

        self.output_dim = output_dim

        self.bn = nn.BatchNorm1d(output_dim) if bn else None
        self.activation = activation
        self.mode=mode

        if self.mode=="finetune":
            self.scorenet =nn.Sequential(nn.Conv1d(input_dim,256,1),
                                        nn.BatchNorm1d(256),
                                        nn.GELU(),
                                        nn.Dropout(0.5),
                                        nn.Conv1d(256,256,1),
                                        nn.BatchNorm1d(256),
                                        nn.GELU(),
                                        nn.Dropout(0.5),
                                        nn.Conv1d(256,2,1)
                                        )
            #self.scorenet2 = nn.Linear(input_dim,1)
        self.linear1=nn.Linear(input_dim,output_dim)
        self.linear2=nn.Linear(input_dim,output_dim)
        self.linear3=nn.Linear(input_dim,output_dim)

    def forward(self, args):

        in_feat, label = args
        B, N, C = in_feat.size()

        if self.mode=="pretrain":
            out_feat=torch.zeros(B,N,self.output_dim).cuda()
            mask=(label==0).squeeze(1)

            out_feat[mask]=self.linear1(in_feat[mask])
            mask=(label==1).squeeze(1)
            out_feat[mask]=self.linear2(in_feat[mask])
            mask=(label==2).squeeze(1)
            out_feat[mask]=self.linear3(in_feat[mask])
        else:
            scale=self.scorenet(in_feat.transpose(1,2)).transpose(1,2)#.softmax(dim=-1)
            scale=F.relu(scale)
            out_feat_target=self.linear1(in_feat)
            out_feat_aux=self.linear2(in_feat)
            out_feat_aux_2=self.linear3(in_feat)
            scale2=scale[:,:,0].unsqueeze(-1)
            scale3=scale[:,:,1].unsqueeze(-1)
            out_feat=out_feat_target+scale2*out_feat_aux+scale3*out_feat_aux_2

        if self.bn is not None:
            out_feat = self.bn(out_feat.permute(0,2,1))
        if self.activation is not None:
            out_feat = self.activation(out_feat.permute(0,2,1))

        return out_feat,label
