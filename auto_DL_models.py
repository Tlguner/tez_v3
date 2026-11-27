import torch
import torch.nn as nn

class LSTMModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, units=128, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, units, batch_first=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(units, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.embedding(x)
        out, (hn, cn) = self.lstm(x)
        out = hn[-1]
        out = self.dropout(out)
        out = self.fc(out)
        return self.sigmoid(out)

class BiLSTMModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, units=128, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.bilstm = nn.LSTM(embed_dim, units, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(units * 2, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.embedding(x)
        out, (hn, cn) = self.bilstm(x)
        out = torch.cat((hn[-2], hn[-1]), dim=1)
        out = self.dropout(out)
        out = self.fc(out)
        return self.sigmoid(out)

class GRUModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, units=128, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, units, batch_first=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(units, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.embedding(x)
        out, hn = self.gru(x)
        out = hn[-1]
        out = self.dropout(out)
        out = self.fc(out)
        return self.sigmoid(out)

class CNNModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, filters=64, kernel_size=5, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv = nn.Conv1d(embed_dim, filters, kernel_size=kernel_size, padding=kernel_size // 2)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(filters, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.embedding(x).transpose(1, 2)
        x = self.relu(self.conv(x))
        x = self.pool(x).squeeze(-1)
        x = self.dropout(x)
        out = self.fc(x)
        return self.sigmoid(out)

class HybridModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, filters=64, units=128, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv = nn.Conv1d(embed_dim, filters, kernel_size=5, padding=2)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc1 = nn.Linear(filters, units)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(units, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.embedding(x).transpose(1, 2)
        x = self.conv(x)
        x = self.pool(x).squeeze(-1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        out = self.fc2(x)
        return self.sigmoid(out)

class TextCNNModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, filters=64, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv1 = nn.Conv1d(embed_dim, filters, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(embed_dim, filters, kernel_size=4, padding=2)
        self.conv3 = nn.Conv1d(embed_dim, filters, kernel_size=5, padding=2)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(filters * 3, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.embedding(x).transpose(1, 2)
        c1 = self.pool(torch.relu(self.conv1(x))).squeeze(-1)
        c2 = self.pool(torch.relu(self.conv2(x))).squeeze(-1)
        c3 = self.pool(torch.relu(self.conv3(x))).squeeze(-1)
        out = torch.cat([c1, c2, c3], dim=1)
        out = self.dropout(out)
        out = self.fc(out)
        return self.sigmoid(out)

class StackedLSTMModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, units=128, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, units, num_layers=2, batch_first=True, dropout=dropout_rate if dropout_rate > 0 else 0)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(units, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.embedding(x)
        out, (hn, cn) = self.lstm(x)
        out = hn[-1]
        out = self.dropout(out)
        out = self.fc(out)
        return self.sigmoid(out)

class CNNLSTMModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, filters=64, units=128, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv = nn.Conv1d(embed_dim, filters, kernel_size=5, padding=2)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool1d(2)
        self.lstm = nn.LSTM(filters, units, batch_first=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(units, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.embedding(x).transpose(1, 2)
        x = self.relu(self.conv(x))
        x = self.maxpool(x)
        x = x.transpose(1, 2)
        out, (hn, cn) = self.lstm(x)
        out = hn[-1]
        out = self.dropout(out)
        out = self.fc(out)
        return self.sigmoid(out)

class AutoModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, units=128, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, units, batch_first=True, bidirectional=True)
        self.attn = nn.MultiheadAttention(embed_dim=units * 2, num_heads=4, batch_first=True)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc1 = nn.Linear(units * 2, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.embedding(x)
        gru_out, _ = self.gru(x)
        attn_out, _ = self.attn(gru_out, gru_out, gru_out)
        attn_out = attn_out.transpose(1, 2)
        pooled = self.pool(attn_out).squeeze(-1)
        dense = self.relu(self.fc1(pooled))
        dense = self.dropout(dense)
        out = self.fc2(dense)
        return self.sigmoid(out)
