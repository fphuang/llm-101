import torch
from torch import nn, optim

from src.transformer.model import Transformer

src_vocab_size = 5000
tgt_vocab_size = 5000
d_model = 512
num_heads = 8
num_layers = 6
d_ff = 2048
max_seq_len = 100
dropout = 0.1

def train() -> Transformer:
    _model = Transformer(src_vocab_size, tgt_vocab_size, d_model, num_heads, num_layers, d_ff, max_seq_len, dropout)

    # Generate random sample data
    src_data = torch.randint(1, src_vocab_size, (64, max_seq_len))  # (batch_size, seq_length)
    tgt_data = torch.randint(1, tgt_vocab_size, (64, max_seq_len))  # (batch_size, seq_length)


    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.Adam(_model.parameters(), lr=0.0001, betas=(0.9, 0.98), eps=1e-9)

    _model.train()

    for epoch in range(5):
        optimizer.zero_grad()
        output = _model(src_data, tgt_data[:, :-1])
        loss = criterion(output.contiguous().view(-1, tgt_vocab_size), tgt_data[:, 1:].contiguous().view(-1))
        loss.backward()
        optimizer.step()
        print(f"Epoch: {epoch+1}, Loss: {loss.item()}")

    return _model


def eval(_model: Transformer) -> None:
    _model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    # Generate random sample validation data
    val_src_data = torch.randint(1, src_vocab_size, (64, max_seq_len))  # (batch_size, seq_length)
    val_tgt_data = torch.randint(1, tgt_vocab_size, (64, max_seq_len))  # (batch_size, seq_length)

    with torch.no_grad():
        val_output = _model(val_src_data, val_tgt_data[:, :-1])
        val_loss = criterion(val_output.contiguous().view(-1, tgt_vocab_size), val_tgt_data[:, 1:].contiguous().view(-1))
        print(f"Validation Loss: {val_loss.item()}")


if __name__ == "__main__":
    model = train()
    eval(model)