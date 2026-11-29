import torch
from src.dataset import get_test_datasets
from src.load import ExperimentList
import segmentation_models_pytorch as smp

print('1. Loading dataset...')
ds = get_test_datasets('data/culane_subset')['mixed']

print('2. reading sample 0 (cv2 + albumenatations)...')
img, mask = ds[0]
print('     Sample OK: ', img.shape, mask.shape)

print('3. Loading model on CPU...')
reg = ExperimentList('checkpoints')
m = reg.load_model(reg.list_experiments()[0], device=torch.device('cpu'))

print('4. running forward pass...')
with torch.no_grad():
    probs = m(img.unsqueeze(0)).sigmoid()
print('    Forward OK:', probs.shape)

print('5. running smp.metrics.get_stats...')
stats = smp.metrics.get_stats(probs, mask.unsqueeze(0).long(), mode='binary', threshold=0.5)
print('     Stats Ok:', [s.item() for s in stats])