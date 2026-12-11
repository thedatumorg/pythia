"""
Code adapted from: https://github.com/aladdinpersson/Machine-Learning-Collection/blob/master/ML/Pytorch/Basics/pytorch_simple_CNN.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    def __init__(self, in_channels, seq_length, num_classes, pred_len):
        super().__init__()
        self.in_channels = in_channels
        self.pred_len = pred_len
        self.num_classes = num_classes

        self.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=8,
            kernel_size=(3, 1),
            stride=1,
            padding=(1, 0)
        )
        self.pool = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1), padding=(1, 0))
        self.conv2 = nn.Conv2d(
            in_channels=8,
            out_channels=16,
            kernel_size=(3, 1),
            stride=1,
            padding=(1, 0)
        )

        # Determine flattened feature size after conv + pool layers
        dummy_input = torch.zeros(1, in_channels, seq_length, 1)
        dummy_output = self.features(dummy_input)
        output_size = dummy_output.reshape(dummy_output.size(0), -1).size(1)

        self.fc1 = nn.Linear(output_size, pred_len * num_classes)

    def features(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        return x

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        # x_enc: [B, T, C] → [B, C, T, 1]
        x_enc = x_enc.permute(0, 2, 1).unsqueeze(-1)  
        x_enc = self.features(x_enc)
        x_enc = x_enc.reshape(x_enc.size(0), -1)  # Flatten safely

        x_enc = self.fc1(x_enc)
        y_out = x_enc.reshape(x_enc.size(0), self.pred_len, self.num_classes)  # Reshape safely

        # De-Normalization from Non-stationary Transformer
        dec_out = y_out
        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        
        return dec_out