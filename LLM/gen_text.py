from GPT import *
import tiktoken
tokenizer = tiktoken.get_encoding("gpt2")

def generate_text_simple(model, idx, max_new_tokens, context_size):
    #idx is (batch,n_tokens) array of indicesw in context

    for _ in range(max_new_tokens):
        #only look at the context size of tokens(from the back):
        idx_cond = idx[:, -context_size:]

        #get the logits(predictions)
        with torch.no_grad():
            logits = model(idx_cond) ##batch, n_tokens, vocab_size

        #focus on last row because its the prediction for the unexisting word
        #become (batch,vocab_size)
        logits = logits[:,-1,:]


        #apply softmax to make the row add into 1
        probas = torch.softmax(logits, dim=-1)#along the columns, dimensions preserved but normalized
        #get the idx of the highest probabiluty
        idx_next = torch.argmax(probas, dim=-1, keepdim=True) #(batch, 1)

        #append sample into the sequecne
        idx = torch.cat((idx, idx_next), dim=1)#(batch, n_tokens+1)

    return idx

torch.manual_seed(123)
start_context="ryan is"
encoded = tokenizer.encode(start_context)
print("encoded:", encoded)
encoded_tensor = torch.tensor(encoded).unsqueeze(0)
print("encoded_tensor.shape",encoded_tensor.shape)

model.eval()
out = generate_text_simple(
    model=model,
    idx=encoded_tensor,
    max_new_tokens=4,
    context_size=GPT_CONFIG_124M["context_length"]
)

decoded_text = tokenizer.decode(out.squeeze(0).tolist())
print(decoded_text)
