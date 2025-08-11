import unittest

import torch

class TestMultiply(unittest.TestCase):
    def test_1(self):
        m1 = torch.randn((2, 3))
        m2 = torch.randn((2, 3)).t()
        print(m1)
        print(m2)
        # m3 = m1 * m2
        m3 = torch.mm(m1, m2)
        print(m3)
        m4 = torch.matmul(m1, m2)
        print(m4)
        m5 = m1 @ m2
        print(m5)

    def test2(self):
        m1 = torch.randn(10, 1)
        m2 = torch.rand(6, 1)
        m3 = torch.tensor([1, 2, 3, 4, 5])

        print(m2)
        print(m3 * m2)

    def test3(self):
        m1 = torch.randn((2, 3))
        m2 = torch.randn((2, 3))
        print(m1)
        print(m2)
        print(torch.inner(m1, m2))

    def test4(self):
        m1 = torch.tensor(range(1, 5))
        m2 = torch.tensor(range(5, 9))
        print(m1)
        print(m2)
        print(torch.inner(m1, m2))

    def test_softmax(self):
        m1 = torch.randn((2, 3))
        print(m1)
        print(torch.softmax(m1, dim=1))
        print(torch.softmax(m1, dim=0))

    def test_softmax2(self):
        m = torch.tensor([1, 2, 3, 4]).float()
        print(m)
        print(torch.softmax(m, dim=0))

    def test_view(self):
        m = torch.randn(2, 3)
        print(m)
        print(m.view(3, 2))

    def test_view2(self):
        x = torch.arange(6)
        print(x.view(2, 3))  # Works
        print(x.reshape(2, 3))  # Works
        y = x[::2]
        print(y)

        try:
            print(y.view(3, 1))  # Raises RuntimeError
        except RuntimeError as e:
            print("view error:", e)

        print(y.reshape(3, 1))  # Works, returns a copy