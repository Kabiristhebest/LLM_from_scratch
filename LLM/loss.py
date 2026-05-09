from gen_text import *
import re
import tiktoken
from torch.utils.data import Dataset, DataLoader


inputs = torch.tensor([[16833, 3626,6100],
                      [40, 1107, 588]])

targets = torch.tensor([[3626,6100,345],
                      [1107, 588, 11311]])

with torch.no_grad():
    logits = model(inputs)
torch.manual_seed(123)
probas = torch.softmax(logits, dim=-1)

token_ids = torch.argmax(probas, dim=-1, keepdim=True)
print("Token IDs:\n", token_ids)

#cross entropy loss
#take the probs of target, find log, average and then take negative
#try make this value 0

text_idx = 0
target_probas_1 = probas[text_idx, [0,1,2], targets[text_idx]]
text_idx=1
target_probas_2 = probas[text_idx, [0,1,2], targets[text_idx]]
#print(target_probas_1)
#print(target_probas_2)
log_probas = torch.log(torch.cat((target_probas_1, target_probas_2)))
#print(log_probas)
avg_log_probas = torch.mean(log_probas)
#print(avg_log_probas)
#negative so we miunimze the loss not maximise it
neg_av_log_probas = avg_log_probas *-1

#we can do it in one line of code
logits_flat = logits.flatten(0,1)
targets_flat = targets.flatten()
loss = torch.nn.functional.cross_entropy(logits_flat, targets_flat)
#print(loss)

#perplexity can tell us how certain the mdoel is by doing e^loss
#for example if the result is 47700, the uncertaintly is like random from 47700 tokens
perplexity = torch.exp(loss)
#print(perplexity)

with open("/Users/kabirmirza/Desktop/Desktop/LLM from scratch/LLM/the-verdict.txt","r",encoding="utf-8") as f:
    text_data = f.read()

total_characters= len(text_data)

tokenizer = tiktoken.get_encoding("gpt2")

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


train_ratio = 0.90
split_idx = int(train_ratio * len(text_data))
train_data = text_data[:split_idx]
val_data = text_data[split_idx:]
print(len(val_data))

torch.manual_seed(123)
train_loader = create_dataloader_v1(
    train_data,
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride = GPT_CONFIG_124M["context_length"],
    drop_last=True,
    shuffle=True,
    num_workers=0
)

val_loader = create_dataloader_v1(
    val_data,
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride = GPT_CONFIG_124M["context_length"],
    drop_last=True,
    shuffle=True,
    num_workers=0
)

model = GPTModel(GPT_CONFIG_124M)

def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0,1), target_batch.flatten())
    return loss

def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0
    if len(data_loader)==0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        #only have the num batches in data loader
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch,target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    
    return total_loss/num_batches



device = torch.device("mps")
print(f"Using {device} device")
model.to(device)

torch.manual_seed(123)
with torch.no_grad():
    train_loss = calc_loss_loader(train_loader,model,device)

# print("Training loss:", train_loss)
# print(train_loader['input_batch'])




#backward pass:
