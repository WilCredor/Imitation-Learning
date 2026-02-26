from dataset import ExpertDataset
from torch.utils.data import DataLoader

if __name__ == "__main__":
    ds = ExpertDataset()
    assert len(ds) == 1000
    s, a = ds[0]
    assert s.shape == (8,)
    assert a.shape == (2,)
    print("All tests passed")
    print("Observation:", s)
    print("Action:", a)
