import re
from torch.utils.data import Dataset, DataLoader
import torch
import tiktoken
from LLM.attention import *

with open("the-verdict.txt","r",encoding="utf-8") as f:
    raw_text = f.read()

tokens = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
tokens = [t for t in tokens if t.strip()]
tokens.extend(["<|endoftext|>","<|unk|>"])
vocab = {s: i for i, s in enumerate(dict.fromkeys(tokens))}


class SimpleTokenizerV2:
    def __init__(self,vocab):
        self.str_to_int = vocab
        self.int_to_str = {i:s for s,i in vocab.items()}
    def encode(self,text):
        #Split all the terms by space or punctuation
        preproccesed=re.split(r'([,.:;?_!"()\']|--|\s)',text)
        preproccesed=[item for item in preproccesed if item.strip()]
        #If word not found in training data return toke unknown
        preproccesed = [
            item if item in self.str_to_int
            else "<|unk|>" for item in preproccesed
        ]
        #Return the unique id of each word
        ids = [self.str_to_int[s] for s in preproccesed]
        return ids
    
    def decode(self, ids):
        #Join the words of each id
        text=" ".join([self.int_to_str[i] for i in ids])
        #Replace spaces before punctuation
        text = re.sub(r'\s+([,.?!"()\'])',r'\1', text)
        return text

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





##
#Creating token embeddings
input_ids = torch.tensor([2,3,5,1])
#Small vocab of 6 words compared to gpt-2's 50,257k words
#3 dimensional vector
vocab_size=6
output_dim= 3

torch.manual_seed(123)
embedding_layer = torch.nn.Embedding(vocab_size,output_dim)
#Initializes vectors in a random manner
#vector width is 3 because 3 dimensions, height is 6 because 6 words/tokens
  #print(embedding_layer(torch.tensor([3])))
#to look up specific input ids, just pass through the array
  #print(embedding_layer(input_ids))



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
#print(pos_embeddings)










#Attention:
#RNN leads to context loss because it only passes the final hidden state to the decoder
#assigns weights for each hidden state in input seq when decoder is trying to come out with new sentence 


#Simlified self attention(no trainable weights):
inputs = torch.tensor(
  [[0.43, 0.15, 0.89], # Your     (x^1)
   [0.55, 0.87, 0.66], # journey  (x^2)
   [0.57, 0.85, 0.64], # starts   (x^3)
   [0.22, 0.58, 0.33], # with     (x^4)
   [0.77, 0.25, 0.10], # one      (x^5)
   [0.05, 0.80, 0.55]] # step     (x^6)
)

#Query for x^(2) which is journey
#Z^(2) contains information about x^(2) and all other elements  
#USe dot product to find attention score because it will encode how far apart the vectors are

query=inputs[1]
#initialize attention score as an empty tensor
attn_scores_2=torch.empty(inputs.shape[0])
for i, x_i in enumerate(inputs):
    attn_scores_2[i] = torch.dot(x_i, query)#dot product because cos theta is 0(same angle) means dot product will be bigger and cos thera(1) is 0 means dot product will be smaller
#First element is input embed vecor vs query vector, second is ...
#We need to normalize attention scores so they add up to 1, so we know how much each is weighed for example percentage
#Attention scores and weights are the same other than weights must sum up to 1
attn_weights_2_tmp=attn_scores_2/attn_scores_2.sum()

#However, this doesnt work in extreme examples, as large numbers cause small nymbers to take up a super small percentage
#Therefore we need to make the small values =0 because the small numbers mess up weightage 

#softmax without overflow error prevention:
def softmax_naive(x):
    #dimension is 0 because we are taking the summation for a full row
    return torch.exp(x)/torch.exp(x).sum(dim=0)

attn_weights_2_naive= softmax_naive(attn_scores_2)

#pytorch softmax with -max to avoid overflow and underflow issues(as infinite causes error)
attn_weights_2 = torch.softmax(attn_scores_2, dim=0)
#print(attn_weights_2)

#Final step, sum all the weighted vectors
query = inputs[1]
context_vec_2 = torch.zeros(query.shape)
for i,x_i in enumerate(inputs):
    context_vec_2 += attn_weights_2[i]*x_i


#For All words:
attn_scores = torch.empty(6,6)

#product of inputs matrix*inputs transpose is the exact same thing as dot product
#This is because it comes out to scalar because (1×n)×(n×1)→(1×1)
attn_scores = inputs @ inputs.T
#Softmax to each row, normalize on the column(basically the row)
attn_weights = torch.softmax(attn_scores, dim=-1)
#It is the same as scaling all the vectors and adding them, as when you multiply vectors the same is done column by colummn
# for example one position may be 2(3 5 2)-3(4 2 5)+5(2 1 2) where the outside is the attention weights for that word 
all_context_vecs = attn_weights @ inputs




#
#
#





#Self attention with trainable weights
#three trainable weight matrices:q(query),k(key),v(value)
torch.manual_seed(123)#random numbers
x_2 = inputs[1]
d_in = inputs.shape[1]#row number of the matrix because row needs to equal column of keys
d_out = 2
#Random matrix with column count=d_in, row=do_out(heihgt)
W_query = torch.nn.Parameter(torch.rand(d_in,d_out), requires_grad=False)
W_key = torch.nn.Parameter(torch.rand(d_in,d_out), requires_grad=False)
W_value = torch.nn.Parameter(torch.rand(d_in,d_out), requires_grad=False)

#We can obtain all keys and values via matrix multiplication
keys = inputs @ W_key
values = inputs @ W_value
queries = inputs @ W_query

#print(keys)
keys_2 = keys[1]#journey
#print(keys_2)
query_2= queries[1]
attn_scores_2 = query_2 @ keys.T 
#you can do it for all in one
attn_scores= queries @ keys.T
#print(attn_scores)

#Time to normalize!! Calculate attn weights
 
#Scale everyting by root(dim_keys)
#We do this because our inputs was shifted from 3 to 2 dimensions
#Then after this we apply softmax normalization
d_k = keys.shape[-1]
attn_weights = torch.softmax(attn_scores/d_k**0.5, dim=-1)

#When only softmax is applied larger magnitues factored in more, becoming very peaky
#Therefore we scale to reduce the magnitude
#As diminesions goes up varience goes up
#Sqrt keeps varience close to one

#Last step:multiply value vector by attention weight to calc importance
#sum these values
cont_vec=attn_weights @ values


torch.manual_seed(789)
sa_v2=SelfAttention_v1(d_in,d_out)




#
#
#





#CASUAL ATTENTION
#it is a special form of special attention which restricts the model to only see previous or current tokens relative to the query
#essentially masking out everything above the diagonal

queries = sa_v2.W_query(inputs)
keys = sa_v2.W_key(inputs)
attn_scores = queries @ keys.T
attn_weights = torch.softmax(attn_scores/ keys.shape[-1]**0.5,dim=-1)

#making the mask
context_length=attn_scores.shape[0]
mask_simple=torch.tril(torch.ones(context_length,context_length))
masked_simple=attn_weights*mask_simple
#now we need to renormalize the attention weights using the summation method
row_sums=masked_simple.sum(dim=1,keepdim=True)
masked_simple_norm=masked_simple/row_sums



#However,weights are already influenced by future tokens due to softmax operation
#now instead of applying softmax earlier, we make everything above the diagonal -inf
#this works because the softmax of -inf-e^-inf will be 0
mask = torch.triu(torch.ones(context_length,context_length),diagonal=1)
masked=attn_scores.masked_fill(mask.bool(),-torch.inf)
#apply softmax
attn_weights=torch.softmax(masked/keys.shape[-1]**0.5,dim=-1)

#we need to integrate droput which randomly turns neurons off, ensuring every neuron participates
#prevents overfitting and improves generalisation peformance

#applied after calculated attention scores and after applying attention weights to value vectors
#but its more common to apply after calculating attention weights
#We will use a dropout rate of 50% meaning we mask out have of the attention weights(probabalistic)
#to compansate for this the other values are scaled up by a factor of 2
dropout = torch.nn.Dropout(0.5)
example=torch.ones(6,6)
#print(dropout(example))
#print(dropout(attn_weights))
print(d_in)
batch=torch.stack((inputs,inputs),dim=0)
torch.manual_seed(123)
context_length=batch.shape[1]
ca = CasualAttention(d_in,d_out,context_length,0.0)
context_vec=ca(batch)
# print(context_vec)




#
#
#





#MULTI HEAD ATTENTION
#causual attention is one attention head
#instead of one trainable weight matrix for QKD we have multiple
#We then get multiple query matrix,keys and values.
#now we get multiple context vectors

#earlier we took the 3 dim inputs and turned it into a 2 dim context vector
#with two heads we now have 2 2dim context vectors, which can be combined into a 4 dim context vector

inputs = torch.tensor(
  [[0.43, 0.15, 0.89, 0.55, 0.87, 0.66],
   [0.57, 0.85, 0.64, 0.22, 0.58, 0.33], 
   [0.77, 0.25, 0.10, 0.05, 0.80, 0.55]], # one      (x^5)
)
torch.manual_seed(123)
batch=torch.stack((inputs,inputs),dim=0)
batch_size, context_length, d_in=batch.shape
d_out=6
#print(batch)
mha=MultiHeadAttention(d_in,d_out,context_length,0.0,num_heads=2)
print(mha(batch))

#This multi head attention is inefficient as it uses sequential proccesing
#it is much more efficient to execute this in parallel:
#weight matrix has same dimensions as final context vector
#then we split each queries, keys values into respective heads
#READ IN ATTENTION.PY








# if __name__ == "__main__":
    
#     dataloader = create_dataloader_v1(
#         raw_text, batch_size=1, max_length=4, stride=1, shuffle=False, num_workers=0   
#     )

#     data_iter = iter(dataloader)
#     first_batch = next(data_iter)
#     second_batch = next(data_iter)
#     print(second_batch)


