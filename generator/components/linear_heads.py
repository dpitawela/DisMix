import torch.nn as nn
import torch.nn.functional as F

class MiddleHead(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        num_classes = num_classes - 1
        
        self.avgpool = nn.AdaptiveAvgPool2d(output_size=(1, 1))
        self.flatten = nn.Flatten(start_dim=1)
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, num_classes)
        

    def forward(self, dec_in, q_out):
        x = dec_in + q_out
        x = F.silu(x) # B,4,32,32
        x = self.avgpool(x) # B,4,1,1
        x = self.flatten(x) # B,4
        x = F.silu(self.fc1(x))
        return self.fc2(x)