import torch
from torch import nn, einsum
import torch.nn.functional as F
import cv2
import numpy as np
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from efficient_net.efficientnet_pytorch import EfficientNet
from  modules.TripletAttention import TripletAttention
from  modules.OutlookAttention import OutlookAttention
from modules.MultiDilatelocalAttention import MultiDilatelocalAttention
from modules.AGCA import AGCA
from modules.SimAM import Simam_module
from modules.LiteMLA import LiteMLA
from modules.SHSA import SHSA
from modules.CAA import CAA
from modules.BiLevelRoutingAttention import BiLevelRoutingAttention_nchw
from modules.StokenAttention import StokenAttention
from modules.CBAM import CBAM
from cross.attention import GuidedGatedCrossAttention,ResidualCrossAttention,MultiScaleCrossAttention,SharedAttention,AttentionBlock
# helpers

def exists(val):
    return val is not None


def default(val, d):
    return val if exists(val) else d




class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)



class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)



class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5

        self.attend = nn.Softmax(dim=-1)
        #self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, context=None, kv_include_self=False):
        b, n, _, h = *x.shape, self.heads
#         context = default(context, x)

#         if kv_include_self:
#             context = torch.cat((x, context),
#                                 dim=1)  # cross attention requires CLS token includes itself as key / value

        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), qkv)

        dots = einsum('b h i d, b h j d -> b h i j', q, k) * self.scale

        attn = self.attend(dots)

        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


# transformer encoder, for small and large patches

class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        self.norm = nn.LayerNorm(dim)
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout))
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


# projecting CLS tokens, in the case that small and large patch tokens have different dimensions

class ProjectInOut(nn.Module):
    def __init__(self, dim_in, dim_out, fn):
        super().__init__()
        self.fn = fn

        need_projection = dim_in != dim_out
        self.project_in = nn.Linear(dim_in, dim_out) if need_projection else nn.Identity()
        self.project_out = nn.Linear(dim_out, dim_in) if need_projection else nn.Identity()

    def forward(self, x, *args, **kwargs):
        x = self.project_in(x)
        x = self.fn(x, *args, **kwargs)
        x = self.project_out(x)
        return x




class CrossTransformer_AttnScale(nn.Module):
    def __init__(self, sm_dim, lg_dim, heads=8, dim_head=64, dropout=0.1):
        super().__init__()
        self.attn_sm_to_lg = AttentionBlock(lg_dim, heads, dim_head, dropout)
        self.attn_lg_to_sm = AttentionBlock(sm_dim, heads, dim_head, dropout)
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.beta = nn.Parameter(torch.tensor(0.5))

    def forward(self, sm_cls, sm_tokens, lg_cls, lg_tokens):
        delta_lg = self.attn_sm_to_lg(lg_cls, sm_tokens)
        delta_sm = self.attn_lg_to_sm(sm_cls, lg_tokens)
        lg_cls = lg_cls + self.alpha * delta_lg
        sm_cls = sm_cls + self.beta * delta_sm
        return sm_cls, lg_cls


class MultiScaleEncoder(nn.Module):
    def __init__(
            self,
            *,
            depth,
            sm_dim,
            lg_dim,
            sm_enc_params,
            lg_enc_params,
            cross_attn_heads,
            cross_attn_depth,
            cross_attn_dim_head=64,
            dropout=0.
    ):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Transformer(dim=sm_dim, dropout=dropout, **sm_enc_params),
                Transformer(dim=lg_dim, dropout=dropout, **lg_enc_params),
                CrossTransformer_AttnScale(sm_dim=sm_dim, lg_dim=lg_dim,  heads=cross_attn_heads,
                                     dim_head=cross_attn_dim_head, dropout=dropout)
            ]))

    def forward(self, sm_tokens, lg_tokens):
        for sm_enc, lg_enc, cross_attend in self.layers:
            sm_tokens, lg_tokens = sm_enc(sm_tokens), lg_enc(lg_tokens)

            sm_cls, sm_patch_tokens = sm_tokens[:, :1], sm_tokens[:, 1:]
            lg_cls, lg_patch_tokens = lg_tokens[:, :1], lg_tokens[:, 1:]

            sm_cls, lg_cls = cross_attend(sm_cls, sm_patch_tokens, lg_cls, lg_patch_tokens)

            sm_tokens = torch.cat([sm_cls, sm_patch_tokens], dim=1)
            lg_tokens = torch.cat([lg_cls, lg_patch_tokens], dim=1)

        return sm_tokens, lg_tokens


class GatedFusion(nn.Module):

    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(9, 9, kernel_size=3, padding=1),
            nn.BatchNorm2d(9),
            nn.ReLU(inplace=True),
            nn.Conv2d(9, 3, kernel_size=1),
            nn.Sigmoid()
        )

        self.transform = nn.Sequential(
            nn.Conv2d(9, 9, kernel_size=3, padding=1),
            nn.BatchNorm2d(9),
            nn.ReLU(inplace=True),
            nn.Conv2d(9, 3, kernel_size=1)
        )

    def forward(self, x):
        gate_signal = self.gate(x)

        transformed = self.transform(x)

        return gate_signal * transformed
    
    
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self._max_pooling = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio),
            nn.GELU(),
            nn.Linear(in_channels // reduction_ratio, in_channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Global average pooling
        avg_pool = self.avg_pool(x).view(x.size(0), -1)
        max_pool = self._max_pooling(x).view(x.size(0), -1)
        num_pool = avg_pool+max_pool
        
        # Fully connected layer
        channel_weights = self.fc(num_pool).view(x.size(0), x.size(1), 1, 1)
        
        # Applying channel-wise attention
        x = x + x * channel_weights.expand_as(x)
        return x



class ImageEmbedder(nn.Module):
    def __init__(
            self,
            *,
            dim,
            image_size,
            patch_size,
            dropout=0.,
            efficient_block=2,
            channels
    ):
        super().__init__()
        assert image_size % patch_size == 0, 'Image dimensions must be divisible by the patch size.'
        pretrained_path = "E:/efficient_net/pretrained/efficientnet-b0-355c32eb.pth"
        self.efficient_net = EfficientNet.from_pretrained('efficientnet-b0', weights_path=pretrained_path)
        self.efficient_net.delete_blocks(efficient_block)
        self.efficient_block = efficient_block
        for index, (name, param) in enumerate(self.efficient_net.named_parameters()):
            param.requires_grad = True

        self.patch_size = patch_size#1
        num_patches = 320
        patch_dim = channels * patch_size ** 2
        self.to_patch_embedding = nn.Sequential(

            Rearrange('b (c p3) (h p1) (w p2) -> b (p1 p2 c) (h w p3)', p1 = patch_size, p2 = patch_size, p3 = 1),

        )
        self.outlook_attention=OutlookAttention(dim=320,num_heads=8).cuda()
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches+1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, img):
        x = self.efficient_net.extract_features_at_block(img, self.efficient_block)
        x = rearrange(x, 'b c h w -> b h w c')
        x = self.outlook_attention(x)
        x = rearrange(x, 'b h w c -> b c h w')
        x = self.to_patch_embedding(x)
        b, n, _ = x.shape
        cls_tokens = repeat(self.cls_token, '() n d -> b n d', b=b)
        x = torch.cat((cls_tokens, x), dim=1)
        x += self.pos_embedding[:, :(n + 1)]

        return self.dropout(x)

class CrossEfficientViT(nn.Module):
    def __init__(
            self,
            *,
            config
    ):
        super().__init__()
        image_size = config['model']['image-size']
        num_classes = config['model']['num-classes']
        sm_dim = config['model']['sm-dim']
        sm_channels = config['model']['sm-channels']
        lg_dim = config['model']['lg-dim']
        lg_channels = config['model']['lg-channels']
        sm_patch_size = config['model']['sm-patch-size']
        sm_enc_depth = config['model']['sm-enc-depth']
        sm_enc_heads = config['model']['sm-enc-heads']
        sm_enc_mlp_dim = config['model']['sm-enc-mlp-dim']
        sm_enc_dim_head = config['model']['sm-enc-dim-head']
        lg_patch_size = config['model']['lg-patch-size']
        lg_enc_depth = config['model']['lg-enc-depth']
        lg_enc_mlp_dim = config['model']['lg-enc-mlp-dim']
        lg_enc_heads = config['model']['lg-enc-heads']
        lg_enc_dim_head = config['model']['lg-enc-dim-head']
        cross_attn_depth = config['model']['cross-attn-depth']
        cross_attn_heads = config['model']['cross-attn-heads']
        cross_attn_dim_head = config['model']['cross-attn-dim-head']
        depth = config['model']['depth']
        dropout = config['model']['dropout']
        emb_dropout = config['model']['emb-dropout']

        self.sm_image_embedder = ImageEmbedder(dim=sm_dim, image_size=224, patch_size=1,
                                               dropout=emb_dropout, efficient_block=16, channels=sm_channels)
        self.lg_image_embedder = ImageEmbedder(dim=lg_dim, image_size=224, patch_size=1,
                                               dropout=emb_dropout, efficient_block=16, channels=lg_channels)

        self.multi_scale_encoder = MultiScaleEncoder(
            depth=depth,
            sm_dim=sm_dim,
            lg_dim=lg_dim,
            cross_attn_heads=cross_attn_heads,
            cross_attn_dim_head=cross_attn_dim_head,
            cross_attn_depth=cross_attn_depth,
            sm_enc_params=dict(
                depth=sm_enc_depth,
                heads=sm_enc_heads,
                mlp_dim=sm_enc_mlp_dim,
                dim_head=sm_enc_dim_head
            ),
            lg_enc_params=dict(
                depth=lg_enc_depth,
                heads=lg_enc_heads,
                mlp_dim=lg_enc_mlp_dim,
                dim_head=lg_enc_dim_head
            ),
            dropout=dropout
        )

        self.sm_mlp_head = nn.Sequential(nn.LayerNorm(sm_dim),nn.Linear(sm_dim, num_classes))
        self.lg_mlp_head = nn.Sequential(nn.LayerNorm(lg_dim),nn.Linear(lg_dim, num_classes))
        self.dropout = nn.Dropout(p=0.1)
        self.gatedfusion = GatedFusion()

    def forward(self, img1, img2):
        sm_tokens = self.sm_image_embedder(img1)

        fused_freq = self.gatedfusion(img2)
        lg_tokens = self.lg_image_embedder(fused_freq)
        sm_tokens, lg_tokens = self.multi_scale_encoder(sm_tokens, lg_tokens)

        sm_cls, lg_cls = map(lambda t: t[:, 0], (sm_tokens, lg_tokens))

        sm_logits =self.sm_mlp_head(sm_cls)
        lg_logits =self.lg_mlp_head(lg_cls)
        return sm_logits + lg_logits




class TripletLoss(nn.Module):
    def __init__(self, margin=0.2):
        super(TripletLoss, self).__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        distance_positive = torch.norm(anchor - positive, p=2, dim=1)
        distance_negative = torch.norm(anchor - negative, p=2, dim=1)
        loss = torch.relu(distance_positive - distance_negative + self.margin)
        return loss.mean()
