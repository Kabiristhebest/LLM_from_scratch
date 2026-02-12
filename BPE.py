import importlib
import tiktoken 



tokenizer=tiktoken.get_encoding("gpt2")
def encode(text):
    integers = tokenizer.encode(text, allowed_special={"<|endoftext|>"})

    return integers

def decode(text):
    strings = tokenizer.decode(text)
    return strings
