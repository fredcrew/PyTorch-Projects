import torch
import numpy as np
from sklearn.model_selection import train_test_split
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt


func = lambda x: 1.3*np.sin(x) + 1.3 * np.sin(5.3 * x) + 0.1*x

x_data = np.linspace(0, 10, 800)

noise = np.random.normal(0, 0.4, size=x_data.shape)

y_data = func(x_data) + noise

x = torch.tensor(x_data, dtype=torch.float32).unsqueeze(1)
y = torch.tensor(y_data, dtype=torch.float32).unsqueeze(1)

X_train, X_test, y_train, y_test = train_test_split(x, y, train_size=0.8, test_size=0.2, random_state=2)


model = nn.Sequential(
    nn.Linear(1, 64),
    nn.Tanh(),
    nn.Linear(64, 64),
    nn.Tanh(),
    nn.Linear(64, 32),
    nn.Tanh(),
    nn.Linear(32, 1)
)

loss = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.005)

num_epochs = 4000

loss_array = []
ep = []

for epoch in range(num_epochs):
     optimizer.zero_grad()

     predictions = model(X_train)
     MSE = loss(predictions, y_train)

     MSE.backward()
     optimizer.step()

     if (epoch + 1) % 400 == 0:
        print(f'Epoch [{epoch + 1}/{num_epochs}], MSE Loss: {MSE.item()}')
        loss_array.append(MSE.item())
        ep.append(epoch)


model.eval()
with torch.no_grad():
    predictions = model(X_test)
    test_loss = loss(predictions, y_test)

print(f"Test MSE: {test_loss.item():.6f}")


output = predictions.numpy().flatten()
x_input_test = X_test.numpy().flatten()

idx = np.argsort(x_input_test)



plt.plot(x_data, func(x_data), label='True Model', ms=1)
plt.plot(x_input_test[idx], output[idx], 'r--', label='Neural Network Approximation')
plt.plot(x_data, y_data, 'go', label='Noisy Data', ms=1)
plt.legend()
plt.xlabel('x')
plt.ylabel('y')
plt.title('Neural Network Function Approximation')
plt.show()

