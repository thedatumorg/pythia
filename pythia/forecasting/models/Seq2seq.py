# modified code from https://github.com/bentrevett/pytorch-seq2seq with MIT License

import torch
import torch.nn as nn
import random

class Encoder(nn.Module):
    def __init__(self, input_dim, hid_dim, num_layers, dropout):
        super().__init__()
        self.rnn = nn.GRU(input_dim, hid_dim, num_layers=num_layers, dropout=dropout if num_layers > 1 else 0)

    def forward(self, src):
        device = src.device
        _, batch_size, _ = src.shape
        h0 = torch.zeros(self.rnn.num_layers, batch_size, self.rnn.hidden_size, device=device)
        outputs, hidden = self.rnn(src, h0)
        return hidden

class Decoder(nn.Module):
    def __init__(self, output_dim, hid_dim, num_layers, dropout):
        super().__init__()
        self.rnn = nn.GRU(output_dim, hid_dim, num_layers=num_layers, dropout=dropout if num_layers > 1 else 0)
        self.fc_out = nn.Linear(hid_dim, output_dim)

    def forward(self, input, hidden):
        output, hidden = self.rnn(input.unsqueeze(0), hidden)
        prediction = self.fc_out(output.squeeze(0))
        return prediction, hidden

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        # src: [L_in, B, C], trg: [L_out, B, C]
        trg_len, batch_size, feature_dim = trg.shape

        outputs = torch.zeros(trg_len, batch_size, feature_dim).to(self.device)

        hidden = self.encoder(src)
        input = trg[0]  # first timestep: [B, C]
        outputs[0] = input

        for t in range(1, trg_len):
            output, hidden = self.decoder(input, hidden)  # [B, C]
            outputs[t] = output
            teacher_force = random.random() < teacher_forcing_ratio
            input = trg[t] if teacher_force else output

        return outputs  # [L_out, B, C]

class Model(nn.Module):
    def __init__(self,
                 input_dim,
                 output_dim,
                 hid_dim=64,
                 num_layers=2,
                 dropout=0.1,
                 device='cuda',
                 configs=None):
        super().__init__()

        self.device = device

        # Optional access to configs
        self.seq_len = configs.seq_len if configs is not None else None
        self.pred_len = configs.pred_len if configs is not None else None

        # Construct encoder/decoder and seq2seq wrapper
        self.encoder = Encoder(input_dim, hid_dim, num_layers, dropout)
        self.decoder = Decoder(output_dim, hid_dim, num_layers, dropout)
        self.seq2seq = Seq2Seq(self.encoder, self.decoder, device)

    def forward(self, batch_x, batch_x_mark=None, dec_inp=None, batch_y_mark=None):

        # Normalization from Non-stationary Transformer
        x_enc = batch_x
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        # Prepare decoder input
        batch_x = x_enc
        src = batch_x.transpose(0, 1)
        trg = dec_inp.transpose(0, 1) 
        out = self.seq2seq(src, trg)   
        out = out.transpose(0, 1) 

        # De-Normalization from Non-stationary Transformer
        dec_out = out
        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(1, dec_out.shape[1], 1))
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(1, dec_out.shape[1], 1))
        return dec_out