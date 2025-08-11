import unittest
from src.transformer.model import PositionalEncoding
import torch


class TestPositionalEncoding(unittest.TestCase):
    def test1(self):
        pos_encoder = PositionalEncoding(d_model=10, max_seq_len=10)
        x = torch.randn(10, 10)
        print(pos_encoder(x))
