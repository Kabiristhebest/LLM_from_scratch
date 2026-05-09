import torch
import torch.nn as nn
from dummy_GPT import GELU

class ExampleDeepNeuralNetwork(nn.Module):
    def __init__(self,layer_sizes,use_shortcut):
        super().__init__()
        self.use_shortcut = use_shortcut
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Linear(layer_sizes[0],layer_sizes[1],GELU())),
            nn.Sequential(nn.Linear(layer_sizes[1],layer_sizes[2],GELU())),
            nn.Sequential(nn.Linear(layer_sizes[2],layer_sizes[3],GELU())),
            nn.Sequential(nn.Linear(layer_sizes[3],layer_sizes[4],GELU())),
            nn.Sequential(nn.Linear(layer_sizes[4],layer_sizes[5],GELU()))
        ])

    def forward(self,x):
        for layer in self.layers:
            #compte output of current layer
            layer_output = layer(x)
            #check for shortcut
            if self.use_shortcut and x.shape == layer_output.shape:
                x = x+layer_output
            else:
                x = layer_output
        return x
    

layer_sizes = [3,3,3,3,3,1]
sample_input = torch.tensor([[1., 0., -1.]])
torch.manual_seed(123)
model_without_shortcut = ExampleDeepNeuralNetwork(
    layer_sizes,use_shortcut=True
)

def print_gradients(model,x):
    output=model(x)
    target = torch.tensor([[0.]])

    #Calcualte loss
    loss = nn.MSELoss()
    loss = loss(output, target)
    print(loss)
    #backward pass to calcualte gradients
    loss.backward()
    print(loss)
    for name,param in model.named_parameters():
        if 'weight' in name:
            #print the mean gradient of weights
            print(f"{name} has a mean of {param.grad.abs().mean().item()}")

print_gradients(model_without_shortcut,sample_input)