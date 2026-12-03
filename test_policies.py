import unittest
from policies import accept_trajectory, split_resources

class Lab3PublicTests(unittest.TestCase):
    def test_accept_trajectory(self):
        self.assertIs(accept_trajectory(5,5,0),True); self.assertIs(accept_trajectory(5,4,1),True); self.assertIs(accept_trajectory(5,3,1),False)
    def test_resource_split(self):
        self.assertEqual(split_resources(8,0.5),(4,4))
        for frac in [0.01,0.25,0.75,0.99]:
            r,t=split_resources(8,frac); self.assertEqual(r+t,8); self.assertGreaterEqual(r,1); self.assertGreaterEqual(t,1)

if __name__ == "__main__": unittest.main(verbosity=2)
