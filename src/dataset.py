from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

IMG_HEIGHT, IMG_WIDTH = 288, 512

TEST_SPLITS = {
    "mixed": "list/list/test.txt",
    "night": "list/list/test_split/test8_night.txt",
    "glare": "list/list/test_split/test2_hlight.txt",
}


def get_eval_transform():
    return A.Compose([
        A.Resize(IMG_HEIGHT, IMG_WIDTH),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

def unnormalize(image_tensor: torch.Tensor) -> np.ndarray:
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image = image_tensor.detach().cpu().permute(1, 2, 0).numpy()
    return np.clip(image * std + mean, 0.0, 1.0)


class CULaneSubset(Dataset):
    def __init__(self, root_dir: str | Path, list_file: str, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform

        list_path = self.root_dir / list_file
        with open(list_path, "r") as f:
            self.samples = [line.strip().split()[0].lstrip("/") for line in f if line.strip()]

    def __len__(self) -> int:
        return len(self.samples)

    def _resolve_mask_path(self, image_relative_path: str) -> Path:
        mask_relative_path = image_relative_path.replace(".jpg", ".png")
        cand_paths = [
            self.root_dir / "laneseg_label_w16_test" / "laneseg_label_w16_test" / mask_relative_path,
            self.root_dir / "laneseg_label_w16" / "laneseg_label_w16" / mask_relative_path
        ]
        for path in cand_paths:
            if path.exists():
                return path
        raise FileNotFoundError(f"> mask file not found for {image_relative_path}")

    def __getitem__(self, idx):
        image_relative_path = self.samples[idx]
        image_path = self.root_dir / image_relative_path
        mask_path = self._resolve_mask_path(image_relative_path)

        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"> image not found fir {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        # convert multiclass (0, 1, 2, 3, 4) -> binary (0.0 or 1.0)
        mask = (mask > 0).astype(np.float32)

        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed["image"]
            # shape becomes (1, H, W) to match model output (B, 1, H, W)
            mask = transformed["mask"].unsqueeze(0).float()

        return image, mask


def get_test_datasets(root_dir: str | Path) -> dict[str, CULaneSubset]:
    transform = get_eval_transform()
    return {
        split_name: CULaneSubset(root_dir, relative_list, transform=transform)
        for split_name, relative_list in TEST_SPLITS.items()
    }
