import torch
import torch.nn as nn

class LSTMModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, units=64, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, units, batch_first=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(units, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.embedding(x)
        _, (h_n, _) = self.lstm(out)
        out = self.dropout(h_n[-1])
        out = self.fc(out)
        return self.sigmoid(out)

class BiLSTMModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, units=64, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, units, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(units * 2, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.embedding(x)
        _, (h_n, _) = self.lstm(out)
        out = torch.cat((h_n[-2], h_n[-1]), dim=1)
        out = self.dropout(out)
        out = self.fc(out)
        return self.sigmoid(out)

class GRUModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, units=64, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, units, batch_first=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(units, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.embedding(x)
        _, h_n = self.gru(out)
        out = self.dropout(h_n[-1])
        out = self.fc(out)
        return self.sigmoid(out)

class CNNModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, filters=64, kernel_size=5, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv = nn.Conv1d(embed_dim, filters, kernel_size, padding=kernel_size // 2)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(filters, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.embedding(x).transpose(1, 2)
        out = self.relu(self.conv(out))
        out = self.pool(out).squeeze(-1)
        out = self.dropout(out)
        out = self.fc(out)
        return self.sigmoid(out)

class HybridModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, filters=64, units=64, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv = nn.Conv1d(embed_dim, filters, kernel_size=5, padding=2)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc1 = nn.Linear(filters, units)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(units, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.embedding(x).transpose(1, 2)
        out = self.relu(self.conv(out))
        out = self.pool(out).squeeze(-1)
        out = self.relu(self.fc1(out))
        out = self.dropout(out)
        out = self.fc2(out)
        return self.sigmoid(out)

class TextCNNModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, filters=64, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv1 = nn.Conv1d(embed_dim, filters, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(embed_dim, filters, kernel_size=4, padding=2)
        self.conv3 = nn.Conv1d(embed_dim, filters, kernel_size=5, padding=2)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(filters * 3, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        emb = self.embedding(x).transpose(1, 2)
        o1 = self.pool(self.relu(self.conv1(emb))).squeeze(-1)
        o2 = self.pool(self.relu(self.conv2(emb))).squeeze(-1)
        o3 = self.pool(self.relu(self.conv3(emb))).squeeze(-1)
        out = torch.cat([o1, o2, o3], dim=1)
        out = self.dropout(out)
        out = self.fc(out)
        return self.sigmoid(out)

class StackedLSTMModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, units=64, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, units, num_layers=2, batch_first=True, dropout=dropout_rate)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(units, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.embedding(x)
        _, (h_n, _) = self.lstm(out)
        out = self.dropout(h_n[-1])
        out = self.fc(out)
        return self.sigmoid(out)

class CNNLSTMModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, filters=64, units=64, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv = nn.Conv1d(embed_dim, filters, kernel_size=5, padding=2)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(2)
        self.lstm = nn.LSTM(filters, units, batch_first=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(units, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.embedding(x).transpose(1, 2)
        out = self.pool(self.relu(self.conv(out))).transpose(1, 2)
        _, (h_n, _) = self.lstm(out)
        out = self.dropout(h_n[-1])
        out = self.fc(out)
        return self.sigmoid(out)

class AutoModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, units=64, num_heads=4, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, units, batch_first=True, bidirectional=True)
        self.attn = nn.MultiheadAttention(embed_dim=units*2, num_heads=num_heads, batch_first=True)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc1 = nn.Linear(units * 2, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.embedding(x)
        gru_out, _ = self.gru(out)
        attn_out, _ = self.attn(gru_out, gru_out, gru_out)
        out = self.pool(attn_out.transpose(1, 2)).squeeze(-1)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return self.sigmoid(out)
