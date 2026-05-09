#use place holder for transformer block and layer normalization
import torch
import torch.nn as nn

class DummyGPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        #place holder for transformer block
        self.trf_blocs = nn.Sequential(
            *[DummyTransformerBlock(cfg) for _ in range(cfg['n_layers'])]
        )

        #place holder for layernorm
        self.final_norm=LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(
            cfg["emb_dim"],cfg["vocab_size"],bias=False
        )


    def forward(self,in_idx):
        batch_size, seq_len=in_idx.shape
        tok_emb = self.tok_emb(in_idx)
        pos_emb = self.pos_emb(torch.arange(seq_len,device=in_idx.device))#gets pos embedding for seqlen
        x = tok_emb+pos_emb
        x = self.drop_emb(x)
        x = self.trf_blocs(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits


class DummyTransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()

    def forward(self,x):
        return x
    

class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self,x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1,keepdim=True,unbiased=False)#unbiased divides by n-1 instead of n
        norm_x = (x-mean) / torch.sqrt(var+self.eps)
        return self.scale * norm_x + self.shift #Trainable parameters to improve learning
        #scale and shift may undo normalization if it helps peformance
 



GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 0,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate":0.1,
    "qkv_bias":False
}


import tiktoken
tokenizer = tiktoken.get_encoding("gpt2")
batch = []
txt1 = "Every effort moves you"
txt2 = "Every day holds a"
batch.append(torch.tensor(tokenizer.encode(txt1)))
batch.append(torch.tensor(tokenizer.encode(txt2)))
batch = torch.stack(batch, dim=0)

torch.manual_seed(123)
model = DummyGPTModel(GPT_CONFIG_124M)
logits = model(batch)#basically probability for the next word, so column dim is context_dim
#print(logits) 


#Layer normalisation keeps the gradients stable
#layer normalisation prevents internal covariente shift(ICS)
#Adjust outputs of neural network to have mean zero and variance one
torch.manual_seed(123)
batch_example = torch.randn(2,5)
layer = nn.Sequential(nn.Linear(5,6),nn.ReLU())
out=layer(batch_example)
mean = out.mean(dim=-1,keepdim=True)
var=out.var(dim=-1,keepdim=True)
out_norm=(out-mean)/torch.sqrt(var)
torch.set_printoptions(sci_mode=False)
# print(out_norm)
# print(out_norm.mean(dim=-1,keepdim=True))
# print(out_norm.var(dim=-1,keepdim=True))
# #print(out)

ln = LayerNorm(emb_dim=5)
out_ln = ln(batch_example)
mean = out_ln.mean(dim=-1, keepdim=True)
var = out_ln.var(dim=-1, unbiased=False, keepdim=True)
#print(mean)
#print(var)



#
#

#GELU activiation:
#implement a small neural network submodule in the transformer(feed forward)
#GELU = x*standard gaussian CDF(x)
#We use an approximation for simplicity

class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self,x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi))*
            (x + 0.044715 * torch.pow(x,3))
        ))
    
#Architecure of FFN is linear layer-->GELU Actviation-->linear layer
#Neurons used after first linear layer is 4*Embedding dimensions
#Second linear layer preserves the dimensions back to emb dimmensions
class FeedForward(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"],4 * cfg["emb_dim"]),#Input is 768, output is 4*768
            GELU(),#Activation on the curve
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"])
        )
    def forward(self,x):
        return self.layers(x)
    
ffn = FeedForward(GPT_CONFIG_124M)
x = torch.rand(2,3,768)
out = ffn(x)
# print(x.shape)
#such a expansion contraction allows for the exploration of a richer representation space
#enhances the models ability to learn from and generalize data 



#
#
