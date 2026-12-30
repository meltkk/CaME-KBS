"""Check ranking, fusion and session probabilities on synthetic inputs."""
import sys
from pathlib import Path
import numpy as np
import torch
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here/'runs/recap_kbs'),str(here/'mechanism_poi')]
from evaluate import smoke,measure
from repeat import RepeatNet
from check_v7 import self_test
smoke()
self_test()
torch.manual_seed(3407)
m=RepeatNet(24,8).eval()
z=m(torch.tensor([[1,1,3],[1,2,2]]),torch.tensor([3,2]))
torch.testing.assert_close(z.sum(1),torch.ones(2))
assert torch.isfinite(z).all()
print('Synthetic session probabilities and merge checks passed.')

