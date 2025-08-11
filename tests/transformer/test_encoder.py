import unittest
import torch
from src.transformer.model import MultiHeadAttention
from src.transformer.model import PositionWiseFeedForward
from src.transformer.model import EncoderLayer


class TestMultiHeadAttention(unittest.TestCase):
    def test1(self):
        mha = MultiHeadAttention(d_model=512, num_heads=8)
        enb_input = torch.randn(10, 5, 512)  # (batch_size, seq_len, d_model)
        output = mha(enb_input, enb_input, enb_input)


class TestPositionWiseFeedForward(unittest.TestCase):
    def test1(self):
        model = PositionWiseFeedForward(d_model=512, d_ff=2048)
        input_tensor = torch.randn(10, 5, 512)  # (batch_size, seq_len, d_model)
        output = model(input_tensor)
        self.assertEqual(output.shape, (10, 5, 512))  # Output shape should match input shape

class TestEncoderLayer(unittest.TestCase):
    def test1(self):
        layer = EncoderLayer(d_model=512, num_heads=8, d_ff=2048)
        input_tensor = torch.randn(10, 5, 512)  # (batch_size, seq_len, d_model)
        output = layer(input_tensor)
        self.assertEqual(output.shape, (10, 5, 512))  # Output shape should match input shape