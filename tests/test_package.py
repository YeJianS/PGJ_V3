import unittest

import pgj


class PackageTest(unittest.TestCase):
    def test_version(self) -> None:
        self.assertEqual(pgj.__version__, "0.1.0")


if __name__ == "__main__":
    unittest.main()
