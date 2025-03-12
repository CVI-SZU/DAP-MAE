from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
#import torch


def weight_init(m):
    # print(m)
    if isinstance(m, torch.nn.Linear):
        torch.nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            torch.nn.init.constant_(m.bias, 0)
    elif isinstance(m, torch.nn.Conv2d):
        torch.nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            torch.nn.init.constant_(m.bias, 0)
    elif isinstance(m, torch.nn.Conv1d):
        torch.nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            torch.nn.init.constant_(m.bias, 0)
    elif isinstance(m, torch.nn.BatchNorm2d):
        torch.nn.init.constant_(m.weight, 1)
        torch.nn.init.constant_(m.bias, 0)
    elif isinstance(m, torch.nn.BatchNorm1d):
        torch.nn.init.constant_(m.weight, 1)
        torch.nn.init.constant_(m.bias, 0)


def get_graph_feature(x, k, idx):
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)

    idx_base = torch.arange(0, batch_size, device=x.device).view(-1, 1, 1) * num_points

    idx = idx + idx_base

    idx = idx.view(-1)

    _, num_dims, _ = x.size()

    x = x.transpose(2, 1).contiguous()

    neighbor = x.view(batch_size * num_points, -1)[idx, :]

    neighbor = neighbor.view(batch_size, num_points, k, num_dims)

    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)

    feature = torch.cat((neighbor - x, neighbor), dim=3)  # (xj-xi, xj): b,n,k,2c

    return feature

# def mix_matrix(self):
#     if self.old_adapter is not None:
#             weight_new = self.adapter.weight.data
#             weight_old = self.old_adapter.weight.data
#             dist = (weight_new - weight_old).abs()
#             U_old, S_old, V_old = torch.linalg.svd(weight_old)
#             P_new = U_old.T @ weight_new
#             dist = (P_new - torch.diag(S_old)@V_old).abs()
#             mask = dist / dist.max()
#             mask += 0.5
#             mask = torch.clamp(mask, max=1)
#             right = P_new * mask + torch.diag(S_old)@V_old * (1-mask)
#             weight = U_old @ right
#             self.adapter.weight.data = weight
#             return
def assign_score(score, point_input):
    B, N, m = score.size()
    score = score.view(B, N, 1, m)
    #print(score.size())
    #print(point_input.size())
    point_output = torch.matmul(score, point_input).view(B, N, -1)  # b,n,k,cout
    return point_output


def get_ed(x, y):
    ed = torch.norm(x - y, dim=-1).reshape(x.shape[0], 1)
    return ed


def assign_kernel_withoutk(in_feat, kernel, M):
    B, Cin, N0 = in_feat.size()
    in_feat_trans = in_feat.permute(0, 2, 1)
    out_feat_half1 = torch.matmul(in_feat_trans, kernel[:Cin]).view(B, N0, M, -1)  # b,n,m,o1
    out_feat_half2 = torch.matmul(in_feat_trans, kernel[Cin:]).view(B, N0, M, -1)  # b,n,m,o1
    if in_feat.size(1) % 2 != 0:
        out_feat_half_coord = torch.matmul(in_feat_trans[:, :, :3], kernel[Cin: Cin + 3]).view(B, N0, M, -1)  # b,n,m,o1
    else:
        out_feat_half_coord = torch.zeros_like(out_feat_half2)
    return out_feat_half1 + out_feat_half2, out_feat_half1 + out_feat_half_coord

class ScoreNet(nn.Module):

    def __init__(self, in_channel, out_channel, hidden_unit=[8, 8], last_bn=False, temp=1):
        super(ScoreNet, self).__init__()
        self.hidden_unit = hidden_unit
        self.last_bn = last_bn
        self.mlp_convs_hidden = nn.ModuleList()
        self.mlp_bns_hidden = nn.ModuleList()
        self.temp = temp

        hidden_unit = list() if hidden_unit is None else copy.deepcopy(hidden_unit)
        hidden_unit.append(out_channel)
        hidden_unit.insert(0, in_channel)
        self.mlo=nn.Linear(2,8)
        self.bn=nn.BatchNorm1d(8)
        for i in range(1, len(hidden_unit)):  # from 1st hidden to next hidden to last hidden

            self.mlp_convs_hidden.append(nn.Linear(hidden_unit[i - 1], hidden_unit[i]))
            self.mlp_bns_hidden.append(nn.BatchNorm1d(hidden_unit[i]))

    def forward(self, label, score_norm='softmax'):
        # xyz : B*3*N*K
        B,N,C = label.size()
        scores = label#.permute(0,2,1)#.unsqueeze()
        #print(scores.size())]
        #scores=self.mlo(scores)
        #scores=self.bn(scores.permute(0,2,1))
        #print(scores)
        for i, conv in enumerate(self.mlp_convs_hidden):
            if i < len(self.mlp_convs_hidden) - 1:
                #print(scores.size())
                scores =conv(scores)
                scores=F.relu(self.mlp_bns_hidden[i](scores.permute(0,2,1)))
                scores=scores.permute(0,2,1)
                #print(scores.size())
            else:  # if the output layer, no ReLU
                scores = conv(scores)
                if self.last_bn:
                    scores = self.mlp_bns_hidden[i](scores)
        #print(scores[1][1])
        if score_norm == 'softmax':
            scores = F.softmax(scores/self.temp, dim=2)  # + 0.5  # B*m*N*K
        elif score_norm == 'sigmoid':
            scores = torch.sigmoid(scores/self.temp)  # + 0.5  # B*m*N*K
        elif score_norm is None:
            scores = scores
        else:
            raise ValueError('Not Implemented!')
        #print(scores[1][1])
        scores = scores#.permute(0, 2, 1)  # B*N*K*m

        return scores


class PAConv(nn.Module):

    def __init__(self, input_dim, output_dim, bn,activation,mode):
        super().__init__()
        #self.score_input = config.get('score_input', 'identity')
        #self.score_norm = softmax
        #self.temp = config.get('temp', 1)
        #self.init = config.get('init', 'kaiming')
        # self.hidden = [8,8,8]
        # self.m = 8
        # self.kernel_input = config.get('kernel_input', 'neighbor')
        # self.input_dim = input_dim
        self.output_dim = output_dim

        self.bn = nn.BatchNorm1d(output_dim) if bn else None
        self.activation = activation
        self.mode=mode
        # if self.kernel_input == 'identity':
        self.kernel_mul = 1
        # elif self.kernel_input == 'neighbor':
        #     self.kernel_mul = 2
        # else:
        #     raise ValueError()

        # if self.score_input == 'identity':
        #     self.scorenet_input_dim = 3
        # elif self.score_input == 'neighbor':
        #     self.scorenet_input_dim = 6
        # elif self.score_input == 'ed7':
        #     self.scorenet_input_dim = 7
        # elif self.score_input == 'ed':
        #     self.scorenet_input_dim = 10
        # else: raise ValueError()

        # if self.init == "kaiming":
        #     _init = nn.init.kaiming_normal_
        # elif self.init == "xavier":
        #     _init = nn.init.xavier_normal_
        # else:
        #     raise ValueError('Not implemented!')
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
        # tensor1 = nn.init.kaiming_normal_(torch.empty(input_dim * self.kernel_mul, output_dim)).contiguous()
        # tensor1 = tensor1.reshape(input_dim * self.kernel_mul,  output_dim)

        # tensor2 = nn.init.kaiming_normal_(torch.empty(input_dim * self.kernel_mul, output_dim)).contiguous()
        # tensor2 = tensor2.reshape(input_dim * self.kernel_mul,  output_dim)
        # self.weightbank1 = nn.Parameter(tensor1, requires_grad=True)
        # self.weightbank2 = nn.Parameter(tensor2, requires_grad=True)
        # for m in self.modules():
        #     weight_init(m)
    def mix_matrix(self,weight_bank_1,weight_bank_2):
            #weight_new = self.adapter.weight.data
            #weight_old = self.old_adapter.weight.data
            dist = (weight_bank_1 - weight_bank_2).abs()
            U_old, S_old, V_old = torch.linalg.svd(weight_bank_1)
            P_new = U_old.T @ weight_bank_2
            dist = (P_new - torch.diag(S_old)@V_old).abs()
            mask = dist / dist.max()
            mask += 0.5
            mask = torch.clamp(mask, max=1)
            right = P_new * mask + torch.diag(S_old)@V_old * (1-mask)
            weight = U_old @ right
            #self.adapter.weight.data = weight
            return weight
    def forward(self, args):
        r"""
            Parameters
            ----------
            in_feat : torch.Tensor
                (B, C, N1, K) tensor of the descriptors of the the features
            grouped_xyz : torch.Tensor
                (B, 3, N1, K) tensor of the descriptors of the the features
            Returns
            -------
            out_feat : torch.Tensor
                (B, C, N1, \sum_k(mlps[k][-1])) tensor of the new_features descriptors
            """

        in_feat, label = args
        B, N, C = in_feat.size()
        #center_xyz = grouped_xyz[..., :1].repeat(1, 1, 1, K)
        #grouped_xyz_diff = grouped_xyz - center_xyz  # b,3,n1,k
        # if self.kernel_input == 'neighbor':
        #     in_feat_c = in_feat[..., :1].repeat(1, 1, 1, K)
        #     in_feat_diff = in_feat - in_feat_c
        #     in_feat = torch.cat((in_feat_diff, in_feat), dim=1)

        # ed = get_ed(center_xyz.permute(0, 2, 3, 1).reshape(B * N1 * K, -1),
        #             grouped_xyz.permute(0, 2, 3, 1).reshape(B * N1 * K, -1)).reshape(B, 1, N1, K)
        # if self.score_input == 'neighbor':
        #     xyz = torch.cat((grouped_xyz_diff, grouped_xyz), dim=1)
        # elif self.score_input == 'identity':
        #     xyz = grouped_xyz_diff
        # elif self.score_input == 'ed7':
        #     xyz = torch.cat((center_xyz, grouped_xyz_diff, ed), dim=1)
        # elif self.score_input == 'ed10':
        #     xyz = torch.cat((center_xyz, grouped_xyz, grouped_xyz_diff, ed), dim=1)
        # else:
        #     raise NotImplementedError

        #scores = self.scorenet(label)  # b,n,k,m
        #scores_2=self.scorenet(label_2)
        #weight_bank_1=torch.matmul(scores_1,self.weightbank)
        #weight_bank_2=torch.matmul(scores_2,self.weightbank)
        #print(scores)
        #print(self.weightbank)

        if self.mode=="pretrain":
            out_feat=torch.zeros(B,N,self.output_dim).cuda()
            mask=(label==0).squeeze(1)
            #print(1)
            #print(in_feat[mask].size())
            out_feat[mask]=self.linear1(in_feat[mask])
            mask=(label==1).squeeze(1)
            out_feat[mask]=self.linear2(in_feat[mask])
            mask=(label==2).squeeze(1)
            out_feat[mask]=self.linear3(in_feat[mask])
        else:
            scale=self.scorenet(in_feat.transpose(1,2)).transpose(1,2)#.softmax(dim=-1)
            scale=F.relu(scale)
            out_feat_target=self.linear1(in_feat)
            #mask=(label==1).squeeze(1)
            out_feat_aux=self.linear2(in_feat)
            out_feat_aux_2=self.linear3(in_feat)
            #scale1=scale[:,:,0].unsqueeze(-1)
            scale2=scale[:,:,0].unsqueeze(-1)
            scale3=scale[:,:,1].unsqueeze(-1)
            out_feat=out_feat_target+scale2*out_feat_aux+scale3*out_feat_aux_2

        if self.bn is not None:
            out_feat = self.bn(out_feat.permute(0,2,1))
        if self.activation is not None:
            out_feat = self.activation(out_feat.permute(0,2,1))

        return out_feat,label#, grouped_xyz  # b,o1,n,k   b,3,n1,k

    # def __repr__(self):
    #     return 'PAConv(in_feat: {:d}, out_feat: {:d}, m: {:d}, hidden: {}, scorenet_input: {}, kernel_size: {})'.\
    #         format(self.input_dim, self.output_dim, self.m, self.hidden, self.scorenet_input_dim, self.weightbank.shape)