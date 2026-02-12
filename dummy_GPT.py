#use place holder for transformer block and layer normalization
import torch
import torch.nn as nn

class DummyGPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])



    def forward(self,in_idx):
        batch_size, seq_len=in_idx.shape
        tok_emb = self.tok_emb(in_idx)
        pos_emb = self.pos_emb()
