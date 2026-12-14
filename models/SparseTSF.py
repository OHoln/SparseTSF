import torch
import torch.nn as nn
from layers.Embed import PositionalEmbedding

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()

        # get parameters
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.period_len = configs.period_len
        self.d_model = configs.d_model
        self.model_type = configs.model_type
        assert self.model_type in ['linear', 'mlp']

        # Cropping rule for L or H not divisible by w (project spec, "共同設定"):
        #   input : n = floor(L / w); keep only the last n*w points of the window
        #   output: m = ceil(H / w); predict m*w points, then keep the first H
        # When w divides both L and H this reduces exactly to the original model.
        assert 1 <= self.period_len <= self.seq_len, \
            'period_len must be in [1, seq_len], got {}'.format(self.period_len)
        self.seg_num_x = self.seq_len // self.period_len
        self.seg_num_y = -(-self.pred_len // self.period_len)  # ceil division
        self.x_len = self.seg_num_x * self.period_len
        self.y_len = self.seg_num_y * self.period_len

        self.conv1d = nn.Conv1d(in_channels=1, out_channels=1, kernel_size=1 + 2 * (self.period_len // 2),
                                stride=1, padding=self.period_len // 2, padding_mode="zeros", bias=False)

        if self.model_type == 'linear':
            self.linear = nn.Linear(self.seg_num_x, self.seg_num_y, bias=False)
        elif self.model_type == 'mlp':
            self.mlp = nn.Sequential(
                nn.Linear(self.seg_num_x, self.d_model),
                nn.ReLU(),
                nn.Linear(self.d_model, self.seg_num_y)
            )


    def forward(self, x):
        batch_size = x.shape[0]
        # crop to the most recent n*w points (no-op when w divides L)
        x = x[:, -self.x_len:, :]

        # normalization and permute     b,s,c -> b,c,s  (mean over the cropped window only)
        seq_mean = torch.mean(x, dim=1).unsqueeze(1)
        x = (x - seq_mean).permute(0, 2, 1)

        # 1D convolution aggregation
        x = self.conv1d(x.reshape(-1, 1, self.x_len)).reshape(-1, self.enc_in, self.x_len) + x

        # downsampling: b,c,s -> bc,n,w -> bc,w,n
        x = x.reshape(-1, self.seg_num_x, self.period_len).permute(0, 2, 1)

        # sparse forecasting
        if self.model_type == 'linear':
            y = self.linear(x)  # bc,w,m
        elif self.model_type == 'mlp':
            y = self.mlp(x)

        # upsampling: bc,w,m -> bc,m,w -> b,c,m*w, then keep the first H points
        y = y.permute(0, 2, 1).reshape(batch_size, self.enc_in, self.y_len)
        y = y[:, :, :self.pred_len]

        # permute and denorm
        y = y.permute(0, 2, 1) + seq_mean

        return y
