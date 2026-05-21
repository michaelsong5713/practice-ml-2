import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

values = []
iterations = 20
for num in range(iterations):
    datax  = []
    datay = []
    correcty = []
    generations = 100
    for x in range(-10,10):
        y=2*x+1
        noise_x = np.random.normal(loc=0, scale=2)*0.005
        noise_y = np.random.normal(loc=0, scale=2)*0.005
        datax.append(x+noise_x)
        datay.append(y+noise_y)
        correcty.append(y)

    tensor_x = torch.tensor(datax)
    tensor_y = torch.tensor(datay)

    tensor_x = tensor_x.unsqueeze(1)
    tensor_y = tensor_y.unsqueeze(1)

    class linear_regression(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(1,1)
        def forward(self,x):
            return self.linear(x)

    model = linear_regression()
    loss_func = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(),lr = 0.1)

    for i in range(generations):
        y_pred = model(tensor_x)
        loss = loss_func(y_pred,tensor_y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()  

    with torch.no_grad():
        y_pred = model(tensor_x)
        correct_y = torch.tensor(correcty).unsqueeze(1)
        percentage_error = (y_pred-correct_y).abs()/correct_y.abs()*100
        print(f"Percentage error: {percentage_error.mean().item()}%")
        print(f"Final weight: {model.linear.weight.item()}\n")
        print(f"Final bias: {model.linear.bias.item()}\n")
        values.append([model.linear.weight,model.linear.bias])
        
#The following was vibe-coded to represent my data
weights = [v[0].item() for v in values]
biases = [v[1].item() for v in values]

plt.scatter(biases, weights, color='blue', label='Runs')
plt.axhline(y=2, color='red', linestyle='--', label='Target weight (2)')
plt.axvline(x=1, color='green', linestyle='--', label='Target bias (1)')
plt.xlabel('Bias')
plt.ylabel('Weight')
plt.title('Weight vs Bias across runs')
plt.legend()
plt.savefig('plot.png')
plt.show()