import unittest
from tools.chapters import github_math


class TestGitHubMath(unittest.TestCase):
    def test_inline_punctuation(self):
        self.assertEqual(github_math(r"$x\,y$ and $s_i>0$ or $i<j$"),
                         r"$`x\,y`$ and $`s_i\gt 0`$ or $`i\lt j`$")

    def test_aligned_break(self):
        self.assertEqual(github_math("$$\na&=b\\\\\nc&=d\n$$"),
                         "```math\na&=b\\\\[0pt]\nc&=d\n```")

    def test_consecutive(self):
        self.assertEqual(github_math("Use $n$, then $x_1$.\n\n$$\nx=2\n$$"),
                         "Use $n$, then $`x_1`$.\n\n```math\nx=2\n```")
