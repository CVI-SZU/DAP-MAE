import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from lightly import loss as losses
from timm.models.layers import DropPath, trunc_normal_
# from timm.loss import LabelSmoothingCrossEntropy
from extensions.chamfer_dist import ChamferDistanceL1, ChamferDistanceL2
from .dvae import Group,Group_high
from .dvae import DiscreteVAE, Encoder, ACTPromptedDiscreteVAEwithVIT
from .dvae import Encoder
from .build import MODELS
from utils.checkpoint import get_missing_parameters_message, get_unexpected_parameters_message
from utils.logger import *
from .HDAdapter import HDomainAdapter
import os
from ContrastiveLoss import ContrastiveLossWithinBatch,ContrastiveLoss
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads

        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2] 

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm,finetune=False,with_contrast=False):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.with_contrast=with_contrast
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        self.norm1_contrast = norm_layer(dim)
        self.norm2_contrast = norm_layer(dim)
        self.mlp_contrast = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.attn_contrast = CrossAttention(
                dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.finetune=finetune

    def forward(self, x):
        if self.with_contrast:

            x_token=x[:,:2]
            vis_x=x[:,2:]
            cls = self.norm1_contrast(x_token)
            vis_x = self.norm1(vis_x)

            if self.finetune:
                    cls = cls + self.drop_path(self.attn_contrast(cls, vis_x))
            else:
                    cls = cls + self.drop_path(self.attn_contrast(cls, vis_x.detach()))
            vis_x = vis_x + self.drop_path(self.attn(vis_x))
            cls = self.norm2_contrast(cls)
            vis_x=self.norm2(vis_x)
            cls = cls + self.drop_path(self.mlp_contrast(cls))

            vis_x = vis_x + self.drop_path(self.mlp(vis_x))
            x=torch.cat([cls,vis_x],dim=1)

        else:
            x = x + self.drop_path(self.attn(self.norm1(x)))
            x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x
    
    
class TransformerEncoder(nn.Module):
    """ Transformer Encoder without hierarchical structure
    """

    def __init__(self, embed_dim=768, depth=4, num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.,finetune=False):
        super().__init__()

        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=drop_path_rate[i] if isinstance(drop_path_rate, list) else drop_path_rate,finetune=finetune,with_contrast=True
            )
            for i in range(depth)])
        self.depth=depth
    def forward(self, x, pos):
        for iter, block in enumerate(self.blocks):
           x = block(x + pos)
        return x


class TransformerDecoder(nn.Module):
    def __init__(self, embed_dim=384, depth=4, num_heads=6, mlp_ratio=4., qkv_bias=False, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1, norm_layer=nn.LayerNorm):
        super().__init__()
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=drop_path_rate[i] if isinstance(drop_path_rate, list) else drop_path_rate
            )
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)
        self.head = nn.Identity()

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x, pos, return_token_num):
        for _, block in enumerate(self.blocks):
            x = block(x + pos)

        x = self.head(self.norm(x[:, -return_token_num:]))  # only return the mask tokens predict pixel
        return x
    
class VisableOnlyMaskTransformer(nn.Module):
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config
        # define the transformer argparse
        self.mask_ratio = config.transformer_config.mask_ratio
        self.embed_dim = config.transformer_config.embed_dim
        self.cls_dim = config.transformer_config.cls_dim
        self.depth = config.transformer_config.depth
        self.drop_path_rate = config.transformer_config.drop_path_rate
        self.num_heads = config.transformer_config.num_heads
        print_log(f'[args] {config.transformer_config}', logger='Transformer')
        # embedding
        self.encoder_dims = config.dvae_config.encoder_dims
        self.encoder = Encoder(encoder_channel=self.encoder_dims)
        # bridge encoder and transformer
        if self.encoder_dims != self.embed_dim:
            self.reduce_dim = nn.Linear(self.encoder_dims, self.embed_dim)
        else:
            self.reduce_dim = nn.Identity()
        self.loss_func = nn.MSELoss(reduction='mean')
        self.mask_type = config.transformer_config.mask_type
        self.cls_token = nn.Parameter(torch.randn(1, 1, self.embed_dim))
        self.cls_pos = nn.Parameter(torch.randn(1, 1, self.embed_dim))

        self.pos_embed = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, self.embed_dim),
        )
        self.face_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.obj_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.scene_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.face_pos = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.obj_pos = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.scene_pos = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        dpr = [x.item() for x in torch.linspace(0, self.drop_path_rate, self.depth)]
        self.blocks = TransformerEncoder(
            embed_dim=self.embed_dim,
            depth=self.depth,
            drop_path_rate=dpr,
            num_heads=self.num_heads,
        )

        self.norm = nn.LayerNorm(self.embed_dim)
        # head for token classification
        self.num_tokens = config.dvae_config.num_tokens
        self.lm_head = nn.Linear(self.embed_dim, self.num_tokens)
        # head for cls contrast
        self.adapter=nn.Sequential(
            HDomainAdapter(self.embed_dim,self.embed_dim,True,nn.ReLU(inplace=True),"pretrain"),
            HDomainAdapter(self.embed_dim,self.embed_dim,False,None,"pretrain"),
        )        
        self.proj_head=nn.Linear(self.embed_dim,self.embed_dim)
        # initialize the learnable tokens
        trunc_normal_(self.cls_token, std=.02)
        trunc_normal_(self.cls_pos, std=.02)
        trunc_normal_(self.obj_token, std=.02)
        trunc_normal_(self.obj_pos, std=.02)
        trunc_normal_(self.face_token, std=.02)
        trunc_normal_(self.face_pos, std=.02)
        trunc_normal_(self.scene_token, std=.02)
        trunc_normal_(self.scene_pos, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv1d):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def _mask_center_block(self, center, noaug=False):
        '''
            center : B G 3
            --------------
            mask : B G (bool)
        '''
        # skip the mask
        if noaug or self.mask_ratio == 0:
            return torch.zeros(center.shape[:2]).bool()
        # mask a continuous part
        mask_idx = []
        for points in center:
            # G 3
            points = points.unsqueeze(0)  # 1 G 3
            index = random.randint(0, points.size(1) - 1)
            distance_matrix = torch.norm(points[:, index].reshape(1, 1, 3) - points, p=2,
                                         dim=-1)  # 1 1 3 - 1 G 3 -> 1 G

            idx = torch.argsort(distance_matrix, dim=-1, descending=False)[0]  # G
            ratio = self.mask_ratio
            mask_num = int(ratio * len(idx))
            mask = torch.zeros(len(idx))
            mask[idx[:mask_num]] = 1
            mask_idx.append(mask.bool())

        bool_masked_pos = torch.stack(mask_idx).to(center.device)  # B G

        return bool_masked_pos

    def _mask_center_rand(self, center, noaug=False):
        '''
            center : B G 3
            --------------
            mask : B G (bool)
        '''
        B, G, _ = center.shape
        # skip the mask
        if noaug or self.mask_ratio == 0:
            return torch.zeros(center.shape[:2]).bool()

        self.num_mask = int(self.mask_ratio * G)

        overall_mask = np.zeros([B, G])
        for i in range(B):
            mask = np.hstack([
                np.zeros(G - self.num_mask),
                np.ones(self.num_mask),
            ])
            np.random.shuffle(mask)
            overall_mask[i, :] = mask
        overall_mask = torch.from_numpy(overall_mask).to(torch.bool)

        return overall_mask.to(center.device)  # B G
    def build_token(self,label):
        token=torch.tensor([]).cuda()
        pos=torch.tensor([]).cuda()
        for i in label:
            if i==1:
                token=torch.cat([token,self.face_token],dim=0)
                pos=torch.cat([pos,self.face_pos],dim=0)
            elif i==0:
                token=torch.cat([token,self.obj_token],dim=0)
                pos=torch.cat([pos,self.obj_pos],dim=0)
            else:
                #print(1)
                token=torch.cat([token,self.scene_token],dim=0)
                pos=torch.cat([pos,self.scene_pos],dim=0)
        return token.expand(-1,1,-1),pos.expand(-1,1,-1)
    def feature_loss_function(self,fea, target_fea):
        loss = (fea - target_fea)**2 * ((fea > 0) | (target_fea > 0)).float()
        #print(loss)
        return torch.abs(loss).sum()
    def forward(self, neighborhood, center,label, register_shallow_hook=-1, only_cls_tokens=False, noaug=False):
        # generate mask
        if self.mask_type == 'rand':
            bool_masked_pos_1 = self._mask_center_rand(center, noaug=noaug)
        else:
            bool_masked_pos = self._mask_center_block(center, noaug=noaug)

        group_input_tokens = self.encoder(neighborhood)  # B G C
        group_input_tokens = self.reduce_dim(group_input_tokens)

        batch_size, seq_len, C = group_input_tokens.size()

        x_vis,_=self.paconv((group_input_tokens,label))

        x_vis_1 = x_vis[~bool_masked_pos_1].reshape(batch_size, -1, C)

        pos_1 = self.pos_embed(center)
        vis_pos_1 = pos_1[~bool_masked_pos_1].reshape(batch_size, -1, C)

        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        cls_pos = self.cls_pos.expand(batch_size, -1, -1)
        
        domain_token,domain_pos=self.build_token(label)
        
        x_vis_1 = torch.cat((cls_tokens,domain_token, x_vis_1), dim=1)
        vis_pos_1 = torch.cat((cls_pos,domain_pos, vis_pos_1), dim=1)
        
        # x_vis = torch.cat((cls_tokens,token, x_vis), dim=1)
        # pos_1 = torch.cat((cls_pos,pos, pos_1), dim=1)

        #x_vis_2 = torch.cat((cls_tokens, x_vis_2), dim=1)
        #pos_2 = torch.cat((cls_pos, pos_2), dim=1)
        # transformer
        if register_shallow_hook > 0:
            for idx, blk in enumerate(self.blocks.blocks):
                x_vis = blk(x_vis + pos)
                if idx == register_shallow_hook:
                    x_vis_shallow = x_vis
        else:
            x_vis_1 = self.blocks(x_vis_1, vis_pos_1)
        x_vis_1 = self.norm(x_vis_1)
        if only_cls_tokens:
            return self.cls_head(x_vis[:, 0])
        if register_shallow_hook > 0:
            return x_vis[:, 1:], x_vis[:, 0], x_vis_shallow[:, 1:], bool_masked_pos

        return x_vis_1, bool_masked_pos_1#,loss_align,loss_distill#,loss_l2#,loss_con

class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        #print(qkv_bias)
    def forward(self, x, y):
        B, N, C = y.shape
        kv = self.kv(y).reshape(B, N, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        B, N, C = x.shape
        q = self.q(x).reshape(B, N, 1, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)[0]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x

@MODELS.register_module()
class PointTransformer(nn.Module):
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config

        self.embed_dim = config.embed_dim
        self.depth = config.depth
        self.drop_path_rate = config.drop_path_rate
        self.cls_dim = config.cls_dim
        self.num_heads = config.num_heads

        self.group_size = config.group_size
        self.num_group = config.num_group
        self.encoder_dims = config.encoder_dims

        self.group_divider = Group(num_group=self.num_group, group_size=self.group_size)

        self.encoder = Encoder(encoder_channel=self.encoder_dims)
        if self.encoder_dims != self.embed_dim:
            self.reduce_dim = nn.Linear(self.encoder_dims, self.embed_dim)
        else:
            self.reduce_dim = nn.Identity()

        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.cls_pos = nn.Parameter(torch.randn(1, 1, self.embed_dim))
        self.face_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.face_pos = nn.Parameter(torch.randn(1, 1, self.embed_dim))
        self.obj_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.obj_pos = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.pos_embed = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, self.embed_dim)
        )

        dpr = [x.item() for x in torch.linspace(0, self.drop_path_rate, self.depth)]
        self.blocks = TransformerEncoder(
            embed_dim=self.embed_dim,
            depth=self.depth,
            drop_path_rate=dpr,
            num_heads=self.num_heads,
            finetune=True
        )

        self.norm = nn.LayerNorm(self.embed_dim)

        if config.transfer_type == 'linear':
            # linear head
            self.cls_head_finetune = nn.Sequential(
                nn.Linear(self.embed_dim * 2, self.cls_dim)
            )
        else:
            # mlp-3 head (original head)
            self.cls_head_finetune = nn.Sequential(
                nn.Linear(self.embed_dim * 3, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(256, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(256, self.cls_dim)
            )

        self.build_loss_func()

        # Side-Tuning
        self.setup_side()
        trunc_normal_(self.cls_token, std=.02)
        trunc_normal_(self.cls_pos, std=.02)
        self.adapter=nn.Sequential(
            HDomainAdapter(self.embed_dim,self.embed_dim,True,nn.ReLU(inplace=True),"finetune"),
            HDomainAdapter(self.embed_dim,self.embed_dim,False,None,"finetune")

        )       

        for name,param in self.paconv.named_parameters():
            if "linear" in name:
                print(name)
                param.requires_grad=False    
        if config.transfer_type != 'full':
            # freeze all parameters except bias parameters (BitFit)
            for name, param in self.named_parameters():
                if config.transfer_type == 'mlp-3' or config.transfer_type == 'linear':
                    if not 'cls' in name and not 'HR' in name:  # MLP-3/Linear
                        print(name)
                        param.requires_grad = False  # not update by gradient
                elif config.transfer_type == 'side':
                    if not 'side' in name and not 'cls' in name:  # Side-Tuning
                        param.requires_grad = False  # not update by gradient
                elif config.transfer_type == 'bit-fit':
                    if not 'bias' in name and not 'cls' in name:  # BitFit
                        param.requires_grad = False  # not update by gradient

    def setup_side(self):
        if self.config.transfer_type != "side":
            self.side = None
        else:
            self.side_alpha = nn.Parameter(torch.Tensor([0.0]))
            self.side = Encoder(encoder_channel=self.embed_dim)
            self.side_projection = nn.Linear(self.embed_dim, self.embed_dim, bias=False)

    def build_loss_func(self):
        self.loss_ce = nn.CrossEntropyLoss()
        # self.loss_ce = LabelSmoothingCrossEntropy(smoothing=0.3)

    def get_loss_acc(self, ret, gt):
        loss = self.loss_ce(ret, gt.long())
        pred = ret.argmax(-1)
        acc = (pred == gt).sum() / float(gt.size(0))
        return loss, acc * 100

    def load_model_from_ckpt(self, bert_ckpt_path,experiment_path, custom_loading=False):
        if bert_ckpt_path is not None:
            ckpt = torch.load(bert_ckpt_path)
            torch.save(ckpt,os.path.join(experiment_path, 'pretrained-ckpt-best-copy.pth'))
            if custom_loading:
                base_ckpt = {k.replace("module.point_encoder.", ""): v for k, v in ckpt['state_dict'].items()}
                # base_ckpt = {k.replace("module.decoder.cls.head", "cls_head_finetune"): v for k, v in base_ckpt.items()}
                # base_ckpt = {k.replace("cls_head_finetune.8", "cls_head_finetune.skip"): v for k, v in base_ckpt.items()}
                base_ckpt = {k.replace("encoder", "blocks"): v for k, v in base_ckpt.items()}
                base_ckpt = {k.replace("patch_embed", "encoder"): v for k, v in base_ckpt.items()}
            else:
                base_ckpt = {k.replace("module.", ""): v for k, v in ckpt['base_model'].items()}

            for k in list(base_ckpt.keys()):
                if k.startswith('ACT_encoder'):
                    base_ckpt[k[len('ACT_encoder.'):]] = base_ckpt[k]
                    del base_ckpt[k]
                elif k.startswith('base_model'):
                    base_ckpt[k[len('base_model.'):]] = base_ckpt[k]
                    del base_ckpt[k]

            incompatible = self.load_state_dict(base_ckpt, strict=False)

            if incompatible.missing_keys:
                print_log('missing_keys', logger='Transformer')
                print_log(
                    get_missing_parameters_message(incompatible.missing_keys),
                    logger='Transformer'
                )
            if incompatible.unexpected_keys:
                print_log('unexpected_keys', logger='Transformer')
                print_log(
                    get_unexpected_parameters_message(incompatible.unexpected_keys),
                    logger='Transformer'
                )

            print_log(f'[Transformer] Successful Loading the ckpt from {bert_ckpt_path}', logger='Transformer')
        else:
            print_log('Training from scratch!!!', logger='Transformer')
            self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv1d):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, pts,label):
        neighborhood,_, center = self.group_divider(pts)
        group_input_tokens = self.encoder(neighborhood)  # B G N
        group_input_tokens = self.reduce_dim(group_input_tokens)

        if self.side is not None:
            side_output = self.side(neighborhood)
            side_output = self.side_projection(side_output)

        cls_tokens = self.cls_token.expand(group_input_tokens.size(0), -1, -1)
        cls_pos = self.cls_pos.expand(group_input_tokens.size(0), -1, -1)

        pos = self.pos_embed(center)
        batch_size,length,_=group_input_tokens.shape

        group_input_tokens,_=self.paconv((group_input_tokens,label))

        if label[0]==0: 
            task_token=self.obj_token.expand(group_input_tokens.size(0),-1,-1)
            task_pos=self.obj_pos.expand(group_input_tokens.size(0),-1,-1)
        elif label[0]==1:
            task_token=self.face_token.expand(group_input_tokens.size(0),-1,-1)
            task_pos=self.face_pos.expand(group_input_tokens.size(0),-1,-1)

    
        x = torch.cat((cls_tokens,task_token, group_input_tokens), dim=1)
        pos = torch.cat((cls_pos,task_pos,pos), dim=1)
        # transformer
        x,_ = self.blocks(x, pos)
        x = self.norm(x)
        

        if self.side is not None:
            alpha_squashed = torch.sigmoid(self.side_alpha)
            side_output = alpha_squashed * x[:, 1:] + (1 - alpha_squashed) * side_output
            concat_f = torch.cat([x[:, 0], side_output.max(1)[0]], dim=-1)
        else:
            concat_f = torch.cat([x[:,0],x[:,1], x[:, 2:].max(1)[0]], dim=-1)


        ret = self.cls_head_finetune(concat_f)
        return ret


@MODELS.register_module()
class DAPMaskedAutoencoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.mask_ratio = config.transformer_config.mask_ratio
        self.embed_dim = config.transformer_config.embed_dim
        self.ACT_encoder = VisableOnlyMaskTransformer(config)
        self.group_size = config.dvae_config.group_size
        self.num_group = config.dvae_config.num_group
        self.proj_type = config.transformer_config.proj
        self.drop_path_rate = config.transformer_config.drop_path_rate
        self.decoder_depth = config.transformer_config.decoder_depth
        self.decoder_num_heads = config.transformer_config.decoder_num_heads
        self.cls_loss = config.transformer_config.cls_loss
        self.register_shallow_hook = config.transformer_config.register_shallow_hook
        self.group_high=Group_high(self.num_group,self.group_size)
        if self.cls_loss:
            self.cls_pos = nn.Parameter(torch.randn(1, 1, self.embed_dim))
            trunc_normal_(self.cls_pos, std=.02)


        # grouper
        print_log(f'[ACT] divide point cloud into G{self.num_group} x S{self.group_size} points ...',
                  logger='ACT')
        self.group_divider = Group(num_group=self.num_group, group_size=self.group_size)

        # prediction head
        if self.proj_type == 'conv':
            self.proj_head = nn.Sequential(
                nn.Conv1d(self.embed_dim, self.embed_dim, 1),
            )
        elif self.proj_type == 'linear':
            self.proj_head = nn.Linear(self.embed_dim, config.dvae_config.tokens_dims)
        else:
            self.proj_head = nn.Identity()

        # decoder
        self.build_masked_decoder()
        # loss
        self.loss_type = config.loss
        self.build_loss_func()
        self.proj_layer = nn.Sequential(
                nn.Linear(self.embed_dim, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Linear(256, 256),
                nn.BatchNorm1d(256),

            )
        self.increase_dim = nn.Sequential(
            nn.Conv1d(self.embed_dim, 3 * self.group_size, 1)
        )
        self.super_increase_dim = nn.Sequential(
            nn.Conv1d(self.embed_dim, 3 * self.group_size//4, 1)
        )
        self.loss_func_CD = ChamferDistanceL2().cuda()
        self.features_extract = nn.Sequential(
                nn.Linear(256, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(256, 256),
            )
        self.contrastive=ContrastiveLossWithinBatch(margin=0.35,scale=1.0,method="Cosine")
    def build_tokenizer(self, cfg):
        #print(1)
        self.dvae_tokenizer = ACTPromptedDiscreteVAEwithVIT(cfg)
        #print(1)
        dvae_ckpt = self.config.dvae_config.ckpt
        ckpt = torch.load(dvae_ckpt, map_location='cpu')
        base_ckpt = {k.replace("module.", ""): v for k, v in ckpt['base_model'].items()}
        self.dvae_tokenizer.load_state_dict(base_ckpt, strict=False)
        print_log(f'[dVAE] Successful Loading the ckpt for dvae from {dvae_ckpt}', logger='ACT')

        for param in self.dvae_tokenizer.parameters():
            param.requires_grad = False

    def build_masked_decoder(self):
        if self.mask_ratio > 0.:
            print_log(f'[ACT] build masked decoder for feature prediction ...', logger='ACT')
            self.mask_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
            self.decoder_pos_embed = nn.Sequential(
                nn.Linear(3, 128),
                nn.GELU(),
                nn.Linear(128, self.embed_dim)
            )
            dpr = [x.item() for x in torch.linspace(0, self.drop_path_rate, self.decoder_depth)]
            self.ACT_decoder = TransformerDecoder(
                embed_dim=self.embed_dim,
                depth=self.decoder_depth,
                drop_path_rate=dpr,
                num_heads=self.decoder_num_heads,
            )
            trunc_normal_(self.mask_token, std=.02)
        else:
            print_log(f'[ACT] pretraining without masked decoder ...', logger='ACT')
            self.mask_token = None
            self.ACT_decoder = None

    def build_loss_func(self):
        print_log(f"[ACT] build {self.loss_type} loss function for pretraining ...", logger='ACT')
        if self.loss_type == 'cosine':
            self.loss_func = losses.NegativeCosineSimilarity()
        elif self.loss_type == 'l2':
            self.loss_func = nn.MSELoss(reduction='mean')
        elif self.loss_type == 'smoothl1':
            self.loss_func = nn.SmoothL1Loss(reduction='mean')
        elif self.loss_type == 'ntxent':
            self.loss_func = losses.NTXentLoss(temperature=0.07)
        elif self.loss_type == 'barlow':
            self.loss_func = losses.BarlowTwinsLoss(lambda_param=5.e-3)

    def forward_eval(self, pts):
        with torch.no_grad():
            neighborhood, center = self.group_divider(pts)
            cls_feature = self.ACT_encoder(neighborhood, center, only_cls_tokens=True, noaug=True)
            return cls_feature
        
    def build_token(self,label,num_vis):
        token=torch.tensor([]).cuda()
        pos=torch.tensor([]).cuda()
        for i in label:
            if i==1:
                token=torch.cat([token,self.face_token],dim=0)
                pos=torch.cat([pos,self.face_pos],dim=0)
            else:
                token=torch.cat([token,self.obj_token],dim=0)
                pos=torch.cat([pos,self.obj_pos],dim=0)
        return token.expand(-1,1,-1),pos.expand(-1,1,-1)
    def forward(self, pts,label, noaug=False, **kwargs):

        if noaug:
            return self.forward_eval(pts)
        neighborhood,neighborhood_abs, center = self.group_divider(pts)

        if self.cls_loss:
            x_vis, x_vis_cls, x_vis_shallow, mask = self.ACT_encoder(neighborhood, center,
                                                                     register_shallow_hook=self.register_shallow_hook)
        else:
            x_vis, mask= self.ACT_encoder(neighborhood, center,label)
            x_vis_cls, x_vis_shallow = None, None
        x_token=x_vis[:,:2]
        x_vis=x_vis[:,2:]

        batch_size, seq_length, channel = x_vis.shape

        two_cls_token=self.proj_layer(x_token[:,1].squeeze(1))
        h_x_token=self.features_extract(two_cls_token)
        loss_con_2=self.contrastive(h_x_token.squeeze(1),two_cls_token.detach(),label)
        if self.mask_token is not None:
            pos_emd_vis = self.decoder_pos_embed(center[~mask]).reshape(batch_size, -1, channel)
            pos_emd_mask = self.decoder_pos_embed(center[mask]).reshape(batch_size, -1, channel)
            _, num_mask, _ = pos_emd_mask.shape
            mask_token = self.mask_token.expand(batch_size, num_mask, -1)

            
            x_full_2 = torch.cat([x_vis, mask_token], dim=1)
            pos_full = torch.cat([pos_emd_vis, pos_emd_mask], dim=1)
            
            x_vis = self.ACT_decoder(x_full_2, pos_full, seq_length+num_mask)
            B, M, C = x_vis[:,-num_mask:].shape
            rebuild_points = self.increase_dim(x_vis[:,-num_mask:].transpose(1, 2)).transpose(1, 2).reshape(B * M, -1, 3)
            gt_points=neighborhood[mask].reshape(B*M,-1,3)
            loss_CD=self.loss_func_CD(rebuild_points,gt_points)
        else:
            num_mask = 1
            student_feat = self.proj_head(x_vis)
        return loss_CD,loss_con_2


# utils
@torch.no_grad()
def concat_all_gather(tensor):
    """
    Performs all_gather operation on the provided tensors.
    *** Warning ***: torch.distributed.all_gather has no gradient.
    """
    tensors_gather = [torch.ones_like(tensor)
                      for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(tensors_gather, tensor, async_op=False)

    output = torch.cat(tensors_gather, dim=0)
    return output
