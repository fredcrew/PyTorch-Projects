import torch
import torch.nn as nn
import numpy as np
from PIL import Image, ImageOps

# 1. Recreate architecture and load weights
model = nn.Sequential(
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64, 10),
)
model.load_state_dict(torch.load("mnist_mlp.pth", weights_only=True))
model.eval()

# 2. Load grayscale image (already 28x28)
image_path = "one.jpg"  # <-- Change to your file name
img = Image.open(image_path).convert("L")

# Invert if your digit is dark on a light background (comment out if already white on black)
img = ImageOps.invert(img)

# 3. Normalize (0-1) and flatten to (1, 784)
img_array = np.array(img, dtype=np.float32) / 255.0
img_tensor = torch.tensor(img_array).reshape(1, -1)

# 4. Predict
with torch.no_grad():
    logits = model(img_tensor)
    probabilities = torch.softmax(logits, dim=1)
    predicted_digit = torch.argmax(probabilities, dim=1).item()
    confidence = probabilities[0, predicted_digit].item() * 100

print(f"Predicted Digit: {predicted_digit}")
print(f"Confidence: {confidence:.2f}%")