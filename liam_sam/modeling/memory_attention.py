# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from typing import Optional, Union

import torch
from torch import nn, Tensor
import numpy as np
from liam_sam.modeling.sam.transformer import RoPEAttention

from liam_sam.modeling.sam2_utils import get_activation_fn, get_clones
from contextlib import nullcontext

import numbers

class MemoryAttentionLayer(nn.Module):

    def __init__(
        self,
        activation: str,
        cross_attention: nn.Module,
        d_model: int,
        dim_feedforward: int,
        dropout: float,
        pos_enc_at_attn: bool,
        pos_enc_at_cross_attn_keys: bool,
        pos_enc_at_cross_attn_queries: bool,
        self_attention: nn.Module,
    ):
        super().__init__()
        self.d_model = d_model
        self.dim_feedforward = dim_feedforward
        self.dropout_value = dropout
        self.self_attn = self_attention
        self.cross_attn_image = cross_attention

        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation_str = activation
        self.activation = get_activation_fn(activation)

        # Where to add pos enc
        self.pos_enc_at_attn = pos_enc_at_attn
        self.pos_enc_at_cross_attn_queries = pos_enc_at_cross_attn_queries
        self.pos_enc_at_cross_attn_keys = pos_enc_at_cross_attn_keys

    def _forward_sa(self, tgt, query_pos):
        # Self-Attention
        tgt2 = self.norm1(tgt)
        q = k = tgt2 + query_pos if self.pos_enc_at_attn else tgt2
        tgt2 = self.self_attn(q, k, v=tgt2)
        tgt = tgt + self.dropout1(tgt2)
        return tgt

    def _forward_ca(
            self, 
            tgt, 
            memory, 
            query_pos, 
            pos, 
            num_k_exclude_rope=0,
            rope_exclusion_mask=None,
            k_spatial_indexes=None,
            k_packed_cumulator=None,
            k_max_seqlen=None,
            prof=None,
    ):
        kwds = {}
        rope_case = False
        if isinstance(num_k_exclude_rope,(int,numbers.Integral,np.integer)) and num_k_exclude_rope>0:
            rope_case = True
        elif isinstance(num_k_exclude_rope,torch.Tensor) and torch.any(num_k_exclude_rope>0).item():
            rope_case = True
        elif isinstance(num_k_exclude_rope,np.ndarray) and np.any(num_k_exclude_rope>0):
            rope_case = True
        elif rope_exclusion_mask is not None or k_packed_cumulator is not None:
            rope_case = True
        if rope_case:
            assert isinstance(self.cross_attn_image, RoPEAttention)
            kwds = {"num_k_exclude_rope": num_k_exclude_rope}
            if rope_exclusion_mask is not None:
                kwds['rope_exclusion_mask'] = rope_exclusion_mask
            if prof is not None:
                kwds['prof'] = prof
            if k_spatial_indexes is not None:
                kwds['k_spatial_indexes'] = k_spatial_indexes
            if k_packed_cumulator is not None:
                kwds['k_packed_cumulator'] = k_packed_cumulator  
            if k_max_seqlen is not None:
                kwds['k_max_seqlen'] = k_max_seqlen  
            

        # Cross-Attention
        tgt2 = self.norm2(tgt)
        cm = prof.ctx("_rsfi._prepmem.attentionCA") if (prof and getattr(prof, "ctx", None)) else nullcontext()
        with cm:
            tgt2 = self.cross_attn_image(
                q=tgt2 + query_pos if self.pos_enc_at_cross_attn_queries else tgt2,
                k=memory + pos if self.pos_enc_at_cross_attn_keys else memory,
                v=memory,
                **kwds,
            )
        tgt = tgt + self.dropout2(tgt2)
        return tgt

    def forward(
        self,
        tgt,
        memory,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
        num_k_exclude_rope:  Union[int, torch.Tensor] = 0,
        rope_exclusion_mask: Optional[torch.Tensor] = None, 
        prof=None,
        k_spatial_indexes = None,
        k_packed_cumulator = None,
        k_max_seqlen=None,
        skip_batch_dim=False,
    ) -> torch.Tensor:

        # Self-Attn, Cross-Attn
        cm = prof.ctx("_rsfi._prepmem.attentionSA") if (prof and getattr(prof, "ctx", None)) else nullcontext()
        with cm:
            B = tgt.shape[0] 
            if B > 1 and skip_batch_dim:
                tgt = self._forward_sa(tgt[0:1], query_pos[0:1])
                tgt = tgt.expand(B, *tgt.shape[1:])
                # tgt = tgt.repeat(B, *([1] * (tgt.ndim - 1))) 
            else:
                tgt = self._forward_sa(tgt, query_pos)
        tgt = self._forward_ca(
            tgt, 
            memory, 
            query_pos, 
            pos,
            num_k_exclude_rope, 
            rope_exclusion_mask,
            k_spatial_indexes,
            k_packed_cumulator,
            k_max_seqlen,
            prof
        )
        # MLP
        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout3(tgt2)
        return tgt


class MemoryAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        pos_enc_at_input: bool,
        layer: nn.Module,
        num_layers: int,
        batch_first: bool = True,  # Do layers expect batch first input?
    ):
        super().__init__()
        self.d_model = d_model
        self.layers = get_clones(layer, num_layers)
        self.num_layers = num_layers
        self.norm = nn.LayerNorm(d_model)
        self.pos_enc_at_input = pos_enc_at_input
        self.batch_first = batch_first

    def forward(
        self,
        curr: torch.Tensor,  # self-attention inputs
        memory: torch.Tensor,  # cross-attention inputs
        curr_pos: Optional[Tensor] = None,  # pos_enc for self-attention inputs
        memory_pos: Optional[Tensor] = None,  # pos_enc for cross-attention inputs
        num_obj_ptr_tokens:  Union[int, torch.Tensor] = 0,
        rope_exclusion_mask: Optional[torch.Tensor] = None, 
        prof=None,
        k_spatial_indexes=None,
        k_packed_cumulator=None,
        k_max_seqlen=None,
    ):
        if isinstance(curr, list):
            assert isinstance(curr_pos, list)
            assert len(curr) == len(curr_pos) == 1
            curr, curr_pos = (
                curr[0],
                curr_pos[0],
            )

        if k_packed_cumulator is None:
            assert (
                curr.shape[1] == memory.shape[1]
            ), "Batch size must be the same for curr and memory"

        output = curr
        if self.pos_enc_at_input and curr_pos is not None:
            output = output + 0.1 * curr_pos

        if self.batch_first:
            # Convert to batch first
            output = output.transpose(0, 1)
            curr_pos = curr_pos.transpose(0, 1)
            if k_spatial_indexes is None:
                memory = memory.transpose(0, 1)
                memory_pos = memory_pos.transpose(0, 1)
        
        if k_spatial_indexes is not None:
            memory = memory.squeeze()
            memory_pos = memory_pos.squeeze()

        ct_sa_call = 0
        for layer in self.layers:
            kwds = {}
            if isinstance(layer.cross_attn_image, RoPEAttention):
                kwds = {"num_k_exclude_rope": num_obj_ptr_tokens}
                if k_packed_cumulator is not None:
                    kwds['k_packed_cumulator'] = k_packed_cumulator
                if prof is not None:
                    kwds['prof'] = prof
                if rope_exclusion_mask is not None:
                    kwds['rope_exclusion_mask'] = rope_exclusion_mask
                if k_spatial_indexes is not None:
                    kwds['k_spatial_indexes'] = k_spatial_indexes 
                if k_max_seqlen is not None:
                    kwds['k_max_seqlen'] = k_max_seqlen 
            # else:
                # kwds['skip_batch_dim'] = True
                ct_sa_call+=1
                if ct_sa_call == 1:
                    kwds['skip_batch_dim'] = True



                


            output = layer(
                tgt=output,
                memory=memory,
                pos=memory_pos,
                query_pos=curr_pos,
                **kwds,
            )
        normed_output = self.norm(output)

        if self.batch_first:
            # Convert back to seq first
            normed_output = normed_output.transpose(0, 1)
            curr_pos = curr_pos.transpose(0, 1)

        return normed_output
