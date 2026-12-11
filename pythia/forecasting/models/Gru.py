# -*- coding: utf-8 -*-
"""
Created on Sat Oct 12 11:51:02 2024
implementation modified from: https://github.com/aladdinpersson/Machine-Learning-Collection/blob/master/ML/Pytorch/Basics/pytorch_rnn_gru_lstm.py
Modified by the benchmark authors.
"""
import torch
import torch.nn as nn
import torch.optim as optim
import logging

logger = logging.getLogger(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class GRU(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes, pred_len=1):
        super(GRU, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.pred_len = pred_len
        self.num_classes = num_classes
        
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        
        self.fc = nn.Linear(hidden_size, pred_len * num_classes)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):

        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        # backbone
        x = x_enc
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        out, _ = self.gru(x, h0)
        out = out[:, -1, :]
        out = self.fc(out)
        out = out.view(-1, self.pred_len, self.num_classes)

        # De-Normalization from Non-stationary Transformer
        dec_out = out
        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        
        return dec_out

    def fit(self, X_train, y_train, num_epochs, learning_rate):
        self.train()
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        
        X_train = X_train.to(device)
        y_train = y_train.to(device)

        for epoch in range(num_epochs):
            optimizer.zero_grad()
            outputs = self(X_train)
            loss = criterion(outputs, y_train)
            loss.backward()
            optimizer.step()
            
            if (epoch+1) % 10 == 0:
                logger.debug(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

    def predict(self, X, batch_size=64):
        self.eval()
        X = X.to(device)
        predictions = []
        with torch.no_grad():
            for i in range(0, len(X), batch_size):
                batch_predictions = self(X[i:i+batch_size])
                predictions.append(batch_predictions)
        return torch.cat(predictions).cpu()