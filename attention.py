from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch

class SelfAttention_v1(nn.Module):
    def __init__(self,d_in,d_out,qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in,d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in,d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in,d_out, bias=qkv_bias)
    
    def forward(self,x):
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.T
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5,dim=-1)
        context_vec = attn_weights @ values
        return context_vec
    

class CasualAttention(nn.Module):
    def __init__(self,d_in,d_out,context_length,dropout,qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in,d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in,d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in,d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)#new
        self.register_buffer("mask",torch.triu(torch.ones(context_length,context_length),diagonal=1))#buffer moved to appropriate device(cpu/gpu)
    
    def forward(self,x):
        b,num_tokens,d_in=x.shape #new batch dimension b
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores=queries @ keys.transpose(1,2)#we only care about the matrix dimension not the batch size[0]
        attn_scores.masked_fill_(
            self.mask.bool()[:num_tokens, :num_tokens], -torch.inf# `:num_tokens` to account for cases where the number of tokens in the batch is smaller than the supported context_size
        )
        attn_weights = torch.softmax(
            attn_scores/keys.shape[-1]**0.5,dim=-1
        )
        attn_weights = self.dropout(attn_weights)
        context_vec = attn_weights @ values

        return context_vec
    

#inefficient due to sequential proccesing
class MultiHeadAttentionWrapper(nn.Module):

    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        self.heads= nn.ModuleList(
            [CasualAttention(d_in, d_out, context_length, dropout, qkv_bias)
             for _ in range(num_heads)]
        )
    #cat() is concatanate
    def forward(self,x):
        #sequential processing
        return torch.cat([head(x) for head in self.heads], dim=-1)
    

#Real multi head attention-implementing multihead attention with weight splits:

class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert(d_out % num_heads == 0),\
        "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in,d_out, bias=qkv_bias)
        self.W_key= nn.Linear(d_in,d_out, bias=qkv_bias)
        self.W_value= nn.Linear(d_in,d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # Linear layer to combine head outputs
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length),
                       diagonal=1)
        )

    
    def forward(self,x):
        b,num_tokens,d_in = x.shape

        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        #implicitly split the matrix by adding a 'num_heads' dimension
        #(b, num_tokens,d_out) --> (b, num_tokens, num_heads, head_dim)
        #now grouped by row(token) --> h1r1,h2r1  h1r2,h2r2  h1r3,h2r3
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        #we need to group matricies by "num_head" head
        #(b, num_tokens, num_heads, head_dim) --> (b, num_heads, num_tokens, head_dim)
        #now grouped by head --> h1r1,h1r2,h1r3  h2r1,h2r2,h2r3
        keys = keys.transpose(1,2)
        queries = queries.transpose(1,2)
        values = values.transpose(1,2)

        #find attention scores by finding keys.transpose between num_tokens and head dim
        attn_scores = queries @ keys.transpose(2,3)

        #create mask adujsted to number of tokens
        mask_bool = self.mask.bool()[:num_tokens,:num_tokens]

        #make the upper trianle values -inf for masking
        attn_scores.masked_fill_(mask_bool,-torch.inf)
        
        attn_weights=torch.softmax(attn_scores/keys.shape[-1]**0.5,dim=-1)#dim=-1 because every column of row sums up to 1
        attn_weights = self.dropout(attn_weights)

        #calculate the final context vector(scaling each value and adding it up)
        #(b,num_heads,num_tokens,head_dim)
        #reformat context vectors from
        #(b,num_heads,num_tokens,head_dim) --> (b,num_tokens,num_head,head_dim)
        context_vec = (attn_weights @ values).transpose(1,2)
        
        #now we need to combine the heads
        #flatten each token output into each row --> (b,num_tokens,d_out)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        #final layer which can act as a synthisyser
        context_vec = self.out_proj(context_vec) #optional projection layer

        return context_vec








        