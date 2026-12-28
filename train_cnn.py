"""CNN with material input. Run: python train_cnn.py"""
import torch
from torch import nn

from train import load


class ChessCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("values", torch.tensor(
            [1., 3, 3, 5, 9, 0, -1, -3, -3, -5, -9, 0]))
        self.material = nn.Linear(1, 1)
        layers, channels = [], 17
        for _ in range(5):  # 5 layers of 3x3 filters see an 11x11 area
            layers += [nn.Conv2d(channels, 32, 3, padding=1), nn.ReLU()]
            channels = 32
        self.body = nn.Sequential(
            *layers,
            nn.Conv2d(32, 4, 1), nn.ReLU(), nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(4 * 64, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )
        with torch.no_grad():
            self.material.weight.fill_(0.5)
            self.material.bias.zero_()
            self.body[-1].weight.zero_()
            self.body[-1].bias.zero_()

    def forward(self, x):
        diff = x[:, :12].sum(dim=(2, 3)) @ self.values
        return torch.sigmoid(self.material(diff.unsqueeze(1)) + self.body(x))


if __name__ == "__main__":
    torch.manual_seed(42)
    x_train, y_train = load("train")
    x_val, y_val = load("val")
    loss_fn = nn.MSELoss()
    model = ChessCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best = float("inf")
    for epoch in range(1, 16):
        model.train()
        total = 0.0
        for batch in torch.randperm(len(x_train)).split(128):
            loss = loss_fn(model(x_train[batch]), y_train[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(x_val), y_val).item()
        print(f"epoch {epoch:2d}  train {total / len(x_train):.4f}  val {val:.4f}")
        if val < best:
            best = val
            torch.save(model.state_dict(), "cnn_net.pt")
    print(f"best val loss: {best:.4f}")