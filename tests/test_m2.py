import unittest
from types import SimpleNamespace
import torch
from models.SparseTSF_M2 import Model
from models.SparseTSF import Model as Base
class TestM2(unittest.TestCase):
    def test_shapes_and_gradients(self):
        torch.set_num_threads(2)
        for h in (96,192,336,720):
            c=SimpleNamespace(seq_len=720,pred_len=h,enc_in=7,period_len=168,period_list='6,12,24,48,168',d_model=128,model_type='linear')
            m=Model(c); x=torch.randn(2,720,7); y=m(x)
            self.assertEqual(y.shape,(2,h,7)); torch.testing.assert_close(m.get_weights(),torch.full((5,),.2)); y.square().mean().backward(); self.assertGreater(m.alpha.grad.abs().sum().item(),0)
            c.period_list='168'; m=Model(c); b=Base(c); b.load_state_dict(m.branches[0].state_dict()); torch.testing.assert_close(m(x),b(x))
if __name__=='__main__': unittest.main()
