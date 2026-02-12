import re
from torch.utils.data import Dataset, DataLoader
import torch
import tiktoken

with open("the-verdict.txt","r",encoding="utf-8") as f:
    raw_text = f.read()

#Essentially a look up operation for the tokens
class GPTDatasetV1(Dataset):
    def __init__(self,txt,tokenizer,max_length,stride):
        self.input_ids = []
        self.target_ids = []

        #Tokenize the entire text
        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})

        #Sliding Windows Approach, minus max length to avoid spilling over the end
        #Stride represents how much the input chunk slides by
        for i in range(0, len(token_ids) - max_length, stride):
            #Input chunk token ids 0-max_length
            input_chunk = token_ids[i:i + max_length]
            #Target is 1 after input
            target_chunk = token_ids[i + 1: i + max_length+1]
            #Append row to the tensor, then when i is 1 it goes to the next chunk 
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)
    
    #Returns the input output chunk of a certain row
    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]

def create_dataloader_v1(txt,batch_size=4,max_length=256,stride=128,
                         shuffle=True, drop_last=True, num_workers=0):
    #make subword tokenizer
    tokenizer = tiktoken.get_encoding("gpt2")

    # create dataset rows
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)

    #create dataloader through get item
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )
        
    return dataloader


#Positional embedding-Additional embedding depending to weigh words heavily depending on where they are int the sentence
#Absolute positional embedding-Set depending on the position of the word, added to token embeddings
#Relative pos embedding-Dpending on how far aparrt the tokens are, model can generalize better to a sequence of varying length
vocab_size=50257
output_dim=256

token_embedding_layer = torch.nn.Embedding(vocab_size,output_dim)

#Using a dataloader, with batch size of 8(8 rows) and context length of 4(4 words loaded per row)
max_length=4
dataloader = create_dataloader_v1(
    raw_text, batch_size=8, max_length=max_length,
    stride=max_length, shuffle=False
)
data_iter = iter(dataloader)
inputs, targets = next(data_iter)
#After embedding the tensor is 3 dimesnional(8x4x256) because each token has 256 dimensions
token_embeddings=token_embedding_layer(inputs)
#Create another layer for positional embeddings
#only 4 rows because content size is 4, but still needs 256 dimensions
context_length=max_length
pos_embedding_layer=torch.nn.Embedding(context_length, output_dim)
pos_embeddings = pos_embedding_layer(torch.arange(max_length))

#Add the token embeddings to position embeddings
#Token embedding is 8x4x256, pos is 4x256, which gets dupilcated 8 rows
input_embeddings = token_embeddings+pos_embeddings
