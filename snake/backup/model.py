import torch
import torch.nn as nn

class LinearQNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

    def save(self, filename='model.pth'):
        torch.save(self.state_dict(), filename)

    def load(self, filename='model.pth'):
        self.load_state_dict(torch.load(filename))