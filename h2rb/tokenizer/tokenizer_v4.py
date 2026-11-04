"""Action-only temporal encoder/decoder blocks adapted from the V4 tokenizer."""
from functools import partial
from typing import Optional
import einops
import torch
from torch import nn
import torch.nn.functional as F

class Fp32LayerNorm(nn.LayerNorm):

    def forward(self, input):
        output = F.layer_norm(input.float(), self.normalized_shape, self.weight.float() if self.weight is not None else None, self.bias.float() if self.bias is not None else None, self.eps)
        return output.type_as(input)

def drop_path(x, drop_prob: float=0.0, training: bool=False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor

class DropPath(nn.Module):

    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

class Mlp(nn.Module):

    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0, bias=True):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.act(self.fc1(x))))

class GatedMlp(nn.Module):

    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.SiLU, drop=0.0, bias=True):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = int(2 * (hidden_features or in_features) / 3)
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.fc3 = nn.Linear(in_features, hidden_features, bias=bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.act(self.fc1(x)) * self.fc3(x)))

class SelfAttention(nn.Module):

    def __init__(self, dim, num_heads=8, qkv_bias=False, proj_bias=False, proj_drop=0.0, qk_norm=True, norm_layer=partial(Fp32LayerNorm, bias=False, elementwise_affine=False)):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.wq = nn.Linear(dim, dim, bias=qkv_bias)
        self.wk = nn.Linear(dim, dim, bias=qkv_bias)
        self.wv = nn.Linear(dim, dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)
        if qk_norm:
            self.q_norm = norm_layer(self.head_dim)
            self.k_norm = norm_layer(self.head_dim)
        else:
            self.q_norm = self.k_norm = nn.Identity()

    def forward(self, x, block_mask=None, **kwargs):
        (q, k, v) = (self.wq(x), self.wk(x), self.wv(x))
        q = einops.rearrange(q, 'b n (h d) -> b h n d', h=self.num_heads)
        k = einops.rearrange(k, 'b n (h d) -> b h n d', h=self.num_heads)
        v = einops.rearrange(v, 'b n (h d) -> b h n d', h=self.num_heads)
        (q, k) = (self.q_norm(q), self.k_norm(k))
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=block_mask)
        x = einops.rearrange(x, 'b h n d -> b n (h d)')
        return self.proj_drop(self.proj(x))

class Block(nn.Module):

    def __init__(self, dim, num_heads=None, head_dim=None, mlp_ratio=4.0, qkv_bias=False, proj_bias=False, mlp_bias=False, drop=0.0, drop_path=0.0, act_layer=nn.GELU, norm_layer=partial(Fp32LayerNorm, bias=False, elementwise_affine=False), gated_mlp=False, qk_norm=False, **kwargs):
        super().__init__()
        self.norm1 = norm_layer(dim)
        num_heads = num_heads or dim // head_dim
        self.attn = SelfAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, proj_bias=proj_bias, proj_drop=drop, qk_norm=qk_norm, norm_layer=norm_layer)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        mlp_layer = GatedMlp if gated_mlp else Mlp
        self.mlp = mlp_layer(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, bias=mlp_bias, drop=drop)

    def forward(self, x, block_mask=None, **kwargs):
        x = x + self.drop_path(self.attn(self.norm1(x), block_mask=block_mask))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x

class Transformer(nn.Module):

    def __init__(self, dim=768, depth=12, head_dim=64, mlp_ratio=4.0, qkv_bias=False, proj_bias=False, mlp_bias=False, drop=0.0, drop_path_rate=0.0, act_layer=nn.SiLU, norm_layer=partial(Fp32LayerNorm, bias=False, elementwise_affine=False), gated_mlp=True, qk_norm=True, weight_init_style='xavier'):
        super().__init__()
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([Block(dim=dim, head_dim=head_dim, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, proj_bias=proj_bias, mlp_bias=mlp_bias, drop=drop, drop_path=dpr[i], act_layer=act_layer, norm_layer=norm_layer, gated_mlp=gated_mlp, qk_norm=qk_norm) for i in range(depth)])
        self.weight_init_style = weight_init_style
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if self.weight_init_style == 'xavier':
                    nn.init.xavier_uniform_(m.weight)
                elif self.weight_init_style == 'trunc_normal':
                    nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1.0)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x, block_mask=None):
        for block in self.blocks:
            x = block(x, block_mask=block_mask)
        return x

def build_1d_sincos_posemb(L, embed_dim=1024, temperature=10000.0):
    assert embed_dim % 2 == 0
    pos = torch.arange(L, dtype=torch.float32)
    dim_t = torch.arange(embed_dim // 2, dtype=torch.float32)
    omega = 1.0 / temperature ** (dim_t / (embed_dim // 2))
    out = torch.einsum('n,d->nd', pos, omega)
    pos_emb = torch.cat([torch.sin(out), torch.cos(out)], dim=1)
    return pos_emb.transpose(0, 1).unsqueeze(0).contiguous()

class PositionalEmbedding(nn.Module):

    def __init__(self, dim: int, max_sizes: list[int]):
        super().__init__()
        assert len(max_sizes) == 1
        self.posembs = nn.Parameter(build_1d_sincos_posemb(max_sizes[0], embed_dim=dim), requires_grad=False)

    def forward(self, shape: list[int]) -> torch.Tensor:
        return self.posembs[:, :, :shape[0]]

class PositionalEmbeddingAdder(nn.Module):

    def __init__(self, dim: int, max_sizes: list[int]):
        super().__init__()
        assert len(max_sizes) == 1
        self.posembs = nn.Parameter(build_1d_sincos_posemb(max_sizes[0], embed_dim=dim), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.shape[1]
        pe = einops.rearrange(self.posembs[:, :, :L], '1 D L -> 1 L D')
        return x + pe

class LinearHead(nn.Module):

    def __init__(self, dim: int, dim_out: int, weight_init_style: str='zero'):
        super().__init__()
        self.norm = Fp32LayerNorm(dim, bias=False, elementwise_affine=False)
        self.proj = nn.Linear(dim, dim_out, bias=True)
        if weight_init_style == 'zero':
            nn.init.constant_(self.proj.weight, 0)
        elif weight_init_style == 'xavier':
            nn.init.xavier_uniform_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.constant_(self.proj.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(x))

class LinearLayer(nn.Module):

    def __init__(self, dim_in: int, dim_out: int, weight_init_style: str='xavier'):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out, bias=True)
        if weight_init_style == 'xavier':
            nn.init.xavier_uniform_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.constant_(self.proj.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)

class ActionEncoderV4(nn.Module):

    def __init__(self, action_dim: int, action_horizon: int, emb_dim: int, head_dim: int, depth: int, pdropout: float, num_global_tokens: int=0, num_hand_tokens: int=0):
        super().__init__()
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.emb_dim = emb_dim
        self.num_global_tokens = num_global_tokens
        self.num_hand_tokens = num_hand_tokens
        self.action_proj = nn.Linear(action_dim, emb_dim)
        self.time_pos_emb = PositionalEmbeddingAdder(emb_dim, max_sizes=[action_horizon])
        self.global_tokens = nn.Parameter(torch.randn(num_global_tokens, emb_dim)) if num_global_tokens > 0 else None
        self.hand_tokens = nn.Parameter(torch.randn(num_hand_tokens, emb_dim)) if num_hand_tokens > 0 else None
        self.transformer = Transformer(dim=emb_dim, depth=depth, head_dim=head_dim, drop=pdropout)

    def forward(self, x: torch.Tensor):
        (B, T, D) = x.shape
        Ng = self.num_global_tokens
        Nh = self.num_hand_tokens
        x = self.action_proj(x)
        x = self.time_pos_emb(x)
        parts = []
        if Ng > 0:
            parts.append(self.global_tokens.unsqueeze(0).expand(B, -1, -1))
        parts.append(x)
        if Nh > 0:
            parts.append(self.hand_tokens.unsqueeze(0).expand(B, -1, -1))
        x = torch.cat(parts, dim=1)
        x = self.transformer(x)
        global_out = x[:, :Ng]
        time_out = x[:, Ng:Ng + T]
        hand_out = x[:, Ng + T:]
        return (global_out, time_out, hand_out)

class ReconDecoderV4(nn.Module):

    def __init__(self, action_dim: int, action_horizon: int, emb_dim: int, head_dim: int, depth: int, pdropout: float, decoder_mode: str='self_attention', num_global_tokens: int=0, num_hand_tokens: int=0, token_dim: int=64):
        super().__init__()
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.emb_dim = emb_dim
        self.token_dim = token_dim
        self.decoder_mode = decoder_mode
        self.num_global_tokens = num_global_tokens
        self.num_hand_tokens = num_hand_tokens
        if token_dim != emb_dim:
            self.input_up_proj = nn.Linear(token_dim, emb_dim)
        else:
            self.input_up_proj = nn.Identity()
        self.time_proj = LinearLayer(emb_dim, emb_dim)
        self.time_pos_emb = PositionalEmbeddingAdder(emb_dim, max_sizes=[action_horizon])
        self.head = LinearHead(emb_dim, action_dim)
        if num_global_tokens > 0:
            self.global_proj = LinearLayer(emb_dim, emb_dim)
            self.global_pos_emb = PositionalEmbeddingAdder(emb_dim, max_sizes=[num_global_tokens])
        else:
            self.global_proj = None
            self.global_pos_emb = None
        if num_hand_tokens > 0:
            self.hand_proj = LinearLayer(emb_dim, emb_dim)
            self.hand_pos_emb = PositionalEmbeddingAdder(emb_dim, max_sizes=[num_hand_tokens])
        else:
            self.hand_proj = None
            self.hand_pos_emb = None
        if decoder_mode == 'cross_attention':
            self.query_pos_emb = PositionalEmbedding(emb_dim, max_sizes=[action_horizon])
            self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(d_model=emb_dim, nhead=emb_dim // head_dim, dim_feedforward=4 * emb_dim, dropout=pdropout, activation='gelu', batch_first=True, norm_first=True), num_layers=depth)
        elif decoder_mode == 'self_attention':
            self.transformer = Transformer(dim=emb_dim, depth=depth, head_dim=head_dim, drop=pdropout)
        else:
            raise ValueError(f'Unknown decoder_mode: {decoder_mode}')

    def forward(self, time_tokens: torch.Tensor, global_tokens: Optional[torch.Tensor]=None, hand_tokens: Optional[torch.Tensor]=None) -> torch.Tensor:
        time_tokens = self.input_up_proj(time_tokens)
        if global_tokens is not None and global_tokens.numel() > 0:
            global_tokens = self.input_up_proj(global_tokens)
        if hand_tokens is not None and hand_tokens.numel() > 0:
            hand_tokens = self.input_up_proj(hand_tokens)
        (B, T, E) = time_tokens.shape
        parts = []
        if global_tokens is not None and self.global_proj is not None:
            g = self.global_pos_emb(self.global_proj(global_tokens))
            parts.append(g)
        latents = self.time_pos_emb(self.time_proj(time_tokens))
        parts.append(latents)
        if hand_tokens is not None and self.hand_proj is not None:
            h = self.hand_pos_emb(self.hand_proj(hand_tokens))
            parts.append(h)
        memory = torch.cat(parts, dim=1)
        Ng = global_tokens.shape[1] if global_tokens is not None and self.global_proj is not None else 0
        if self.decoder_mode == 'cross_attention':
            query = self.query_pos_emb(shape=[T])
            query = einops.rearrange(query, '1 E T -> 1 T E').expand(B, -1, -1)
            out = self.decoder(query, memory)
        else:
            out = self.transformer(memory)
            out = out[:, Ng:Ng + T]
        return self.head(out)
