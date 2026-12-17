import torch
import torch.nn as nn
import torch.optim as optim
from tensorflow.keras.datasets import mnist
from sklearn.metrics import accuracy_score


(X_train, y_train), (X_test, y_test) = mnist.load_data()

X_train = X_train / 255.0
X_test = X_test / 255.0

X_train = X_train.reshape(X_train.shape[0], -1)
X_test = X_test.reshape(X_test.shape[0], -1)


X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)

model = nn.Sequential(
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64, 10),
)

loss = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs = 500

for epoch in range(num_epochs):
    optimizer.zero_grad()

    predictions = model(X_train)
    CEL = loss(predictions, y_train)

    CEL.backward()
    optimizer.step()

    if (epoch + 1) % 40 == 0:
        print(f'Epoch [{epoch + 1}/{num_epochs}], CEL Loss: {CEL.item()}')


torch.save(model.state_dict(), "img_model.pth")
model.eval()

with torch.no_grad():
    predictions = model(X_test)
    test_loss = loss(predictions, y_test)
    preds = torch.argmax(predictions, dim=1).numpy()
    accuracy = accuracy_score(y_test.numpy(), preds)

print(f"Test CEL: {test_loss.item():.6f}")
print('Accuracy:', accuracy)
