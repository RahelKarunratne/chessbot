"""Step 3c: train a small value network. Run: python train.py"""
import numpy as np
import torch
from torch import nn


def load(name):
    data = np.load(f"{name}.npz")
    x = torch.tensor(data["x"], dtype=torch.float32)
    y = torch.tensor(data["y"], dtype=torch.float32).unsqueeze(1)
    return x, y


class MaterialNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("values", torch.tensor(
            [1., 3, 3, 5, 9, 0, -1, -3, -3, -5, -9, 0]))
        self.material = nn.Linear(1, 1)
        self.body = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1088, 128), nn.ReLU(),
            nn.Linear(128, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )
        with torch.no_grad():
            self.material.weight.fill_(0.5)
            self.material.bias.zero_()
            self.body[-1].weight.zero_()  # start with no correction
            self.body[-1].bias.zero_()

    def forward(self, x):
        diff = x[:, :12].sum(dim=(2, 3)) @ self.values
        return torch.sigmoid(self.material(diff.unsqueeze(1)) + self.body(x))


def make_model():
    return MaterialNet()


if __name__ == "__main__":
    torch.manual_seed(42)
    x_train, y_train = load("train")
    x_val, y_val = load("val")
    loss_fn = nn.MSELoss()
    baseline = loss_fn(torch.full_like(y_val, y_train.mean().item()), y_val).item()
    print(f"baseline val loss: {baseline:.4f}")

    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best = float("inf")
    for epoch in range(1, 16):
        model.train()
        total = 0.0
        for batch in torch.randperm(len(x_train)).split(128):
            loss = loss_fn(model(x_train[batch]), y_train[batch])
            optimizer.zero_grad()
            loss.backward()     # which way should each weight move?
            optimizer.step()    # move them a little
            total += loss.item() * len(batch)
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(x_val), y_val).item()
        print(f"epoch {epoch:2d}  train {total / len(x_train):.4f}  val {val:.4f}")
        if val < best:
            best = val
            torch.save(model.state_dict(), "value_net.pt")
    print(f"best val loss: {best:.4f} (baseline {baseline:.4f})")