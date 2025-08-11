import unittest

import torch
import torch.nn as nn


class TestNN(unittest.TestCase):
    def test1(self):
        ml = nn.ModuleList(
            [nn.Linear(3, 4),
             nn.Linear(4, 5)])

        seq = nn.Sequential(
            nn.Linear(3, 4),
            nn.Linear(4, 5)
        )

    def test_layernorm(self):
        m = nn.LayerNorm(3)
        x = torch.randn(2, 3)
        print(x)
        print(m(x))
        print(m.weight)
        print(m.bias)

    def test_batch_norm(self):
        x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        print(x)
        bn = nn.BatchNorm1d(3)
        print(bn(x))
