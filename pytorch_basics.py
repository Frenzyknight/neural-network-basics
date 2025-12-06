import torch 
import torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path
#simple linear regression

#create known parameters, things that can be learned from a model
weight = 0.2
bias = 0.4 

#create sample data
start = 0
end = 1
step = 0.02

X = torch.arange(start, end, step).unsqueeze(dim = 1)
y = weight * X + bias 

# print(X[:10], y[:10])

train_split = int(0.8 * len(X))
train_x, train_y = X[:train_split], y[:train_split]
test_x, test_y = X[train_split:], y[train_split:]

# print(len(test_x))

def plot_predictions(train_x = train_x, train_y = train_y, test_x = test_x, test_y = test_y, predictions = None):
    plt.figure(figsize = (10, 7))
    plt.scatter(train_x, train_y, c="r", s=4, label="Training")
    plt.scatter(test_x, test_y, c="b", s=4, label="Test")

    if predictions is not None:
        plt.scatter(test_x, predictions, s=4, c="y", label="Predicted")
    plt.legend(prop={"size": 14})
    plt.show()

class LinearRegressionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(data=torch.randn(1, dtype=torch.float), requires_grad=True)
        self.bias = nn.Parameter(data=torch.rand(1, dtype=torch.float), requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return((self.weights * x) + self.bias)
    
torch.manual_seed(42)
model = LinearRegressionModel()

# print(list(model.parameters()))
# with torch.inference_mode():
#     y_preds = model(test_x)
# print(f"Number of testing sample: {len(test_x)}")
# print(f"Number of predictions made: {len(y_preds)}")
# print(f"Predicted values: {y_preds}")
# plot_predictions(predictions=y_preds)
# print(test_y - y_preds)

loss_fn = nn.L1Loss()
optimiser = torch.optim.SGD(params=model.parameters(),lr=0.01)

epochs = 100

train_loss_values = []
test_loss_values = []
epoch_count = []

for epoch in range(epochs):
    
    model.train()
    y_preds = model(train_x)
    loss: torch.Tensor = loss_fn(y_preds, train_y)
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()

    model.eval()
    with torch.inference_mode():
        test_pred = model(test_x)
        test_loss: torch.Tensor = loss_fn(test_pred, test_y)
    if epoch % 10 == 0:
        epoch_count.append(epoch)
        train_loss_values.append(loss.detach().numpy())
        test_loss_values.append(test_loss.detach().numpy())
    print(f"Epoch: {epoch} | MAE Train Loss: {loss} | MAE Test Loss: {test_loss}")

#visulaize using plt

plt.plot(epoch_count, train_loss_values, label="Train Loss")
plt.plot(epoch_count, test_loss_values, label="Test Loss")
plt.title("Training and test loss curves")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.show()

print(f"Predicted weights and biases: {model.state_dict()}")

MODEL_PATH = Path("models")
MODEL_PATH.mkdir(parents=True, exist_ok=True)
MODEL_NAME = "linear-model.pth"
MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME
torch.save(obj=model.state_dict(), f=MODEL_SAVE_PATH)
print(f"Model saved to {MODEL_SAVE_PATH}")

new_model = LinearRegressionModel()
new_model.load_state_dict(state_dict=torch.load(MODEL_SAVE_PATH))