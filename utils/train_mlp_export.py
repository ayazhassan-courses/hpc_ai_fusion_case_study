# train_mlp_export.py
import torch
import torch.nn as nn
import torch.optim as optim

N = 256
steps = 100

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 32)
        self.fc2 = nn.Linear(32, 256)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

def simulate_pde(params_batch):
    # Placeholder: you can hook actual solver or a precomputed table.
    # For teaching, you can fake a smooth temperature distribution.
    # params_batch: [B, 4]
    B = params_batch.shape[0]
    out = torch.zeros(B, 256)
    # simple radial Gaussian around source as "field"
    for b in range(B):
        x_s, y_s, I, T = params_batch[b]
        xs = int(x_s.item() * 15)
        ys = int(y_s.item() * 15)
        base = torch.zeros(16, 16)
        for i in range(16):
            for j in range(16):
                d2 = (i - ys)**2 + (j - xs)**2
                base[i, j] = I * torch.exp(-d2 / (5.0 + 0.1*T))
        out[b] = base.view(-1)
    return out

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLP().to(device)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    for it in range(2000):
        params = torch.rand(128, 4)  # [0,1]
        params[:,2] = params[:,2] * 10.0   # intensity
        params[:,3] = params[:,3] * 100.0  # Tsim
        target = simulate_pde(params)

        params = params.to(device)
        target = target.to(device)

        pred = model(params)
        loss = loss_fn(pred, target)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if it % 200 == 0:
            print(it, loss.item())

    # export weights in row-major order (out_dim x in_dim)
    with torch.no_grad():
        W1 = model.fc1.weight.cpu().contiguous().numpy()
        b1 = model.fc1.bias.cpu().contiguous().numpy()
        W2 = model.fc2.weight.cpu().contiguous().numpy()
        b2 = model.fc2.bias.cpu().contiguous().numpy()

        W1.tofile("data/mlp_W1.bin")
        b1.tofile("data/mlp_b1.bin")
        W2.tofile("data/mlp_W2.bin")
        b2.tofile("data/mlp_b2.bin")

if __name__ == "__main__":
    train()
