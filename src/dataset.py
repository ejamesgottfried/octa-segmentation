"""PyTorch Dataset for OCTA vessel segmentation, plus dataset-specific
train/test split and k-fold helpers for ROSE-1 and OCTA-500.

Images and masks are loaded as single-channel grayscale (OCTA scans are
already grayscale, and masks are binary vessel/background maps).
"""

import numpy as np
import cv2
from pathlib import Path
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split, KFold

class OCTADataset(Dataset):
    """Loads (image, mask) pairs from parallel lists of file paths.

    `augment=True` applies random flips/rotation/brightness-contrast jitter
    (for training); `augment=False` only normalizes (for val/test), so the
    same class serves all three splits.

    `seed` (optional int) makes the random augmentations repeatable. It is
    needed because albumentations 2.x keeps its OWN random generator, which
    torch.manual_seed / np.random.seed do not touch. Default None keeps the
    old behavior (fresh randomness every run).
    """

    def __init__(self, img_paths, mask_paths, augment=False, seed=None):
        self.img_paths = img_paths
        self.mask_paths = mask_paths
        self.augment = augment


        # validation transform, just normalize
        self.val_transform = A.Compose([
            A.Normalize(mean=0.0, std=1.0, max_pixel_value=255.0), 
            ToTensorV2()
        ])

        # training transform, random augmentations
        self.train_transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(p=0.3),
            A.Normalize(mean=0.0, std=1.0, max_pixel_value=255.0),
            ToTensorV2()
        ], seed=seed)

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = cv2.imread(str(self.img_paths[idx]), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(self.mask_paths[idx]), cv2.IMREAD_GRAYSCALE)

        if img is None or mask is None:
            raise ValueError(f"Failed to load image or mask at index {idx}")

        # Binarize mask to 0/1 (cv2 loads it as 0/255)
        mask = (mask > 127).astype(np.float32)

        if self.augment:
            transformed = self.train_transform(image=img, mask=mask)
        else:
            transformed = self.val_transform(image=img, mask=mask)

        image = transformed['image']
        mask = transformed['mask']

        # Ensure mask is float with a channel dimension: (1, H, W)
        mask = mask.unsqueeze(0).float()

        return image, mask
    

    
def get_kfold_splits(train_img_paths, train_mask_paths,
                     test_img_paths, test_mask_paths,
                     n_splits=5, random_state=42):
    """
    Apply k-fold cross validation to a pre-split dataset.
    Uses ROSE-1's existing train/test split.

    For ROSE-1 SVC: 30 train images → 5 folds of 24 train / 6 val.
                    9 test images held out (passed through unchanged).
    """
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    folds = []
    for train_idx, val_idx in kfold.split(train_img_paths):
        train_imgs = [train_img_paths[i] for i in train_idx]
        train_masks = [train_mask_paths[i] for i in train_idx]
        val_imgs = [train_img_paths[i] for i in val_idx]
        val_masks = [train_mask_paths[i] for i in val_idx]
        folds.append((train_imgs, train_masks, val_imgs, val_masks))

    return {
        'test': (test_img_paths, test_mask_paths),
        'folds': folds
    }


def fixed_val_split(n_items, n_val, seed=42):
    """Split training indices 0..n_items-1 into a fixed validation set and a pool.

    Used by the learning curve: the validation set (for early stopping) must stay
    the SAME for every training size, so only the amount of training data changes.
    The test set is never touched here; this only splits the training list.

    Returns (val_idx, pool_idx), both sorted lists of ints, disjoint, covering all items.
    """
    perm = np.random.default_rng(seed).permutation(n_items)
    return sorted(perm[:n_val].tolist()), sorted(perm[n_val:].tolist())


def nested_subset(pool_size, n, repeat):
    """Positions (into the pool) of the first n items of repeat `repeat`'s shuffled order.

    Each repeat shuffles the pool once, and every training size takes the first n of
    that same order. So within a repeat the subsets are nested: the 10 images are
    inside the 25, which are inside the 50, and so on. That makes the curve smoother,
    because a bigger size only ADDS images and never swaps out the ones before it.
    Different repeats use different orders, so the spread across repeats shows how
    much the result depends on WHICH images you happened to get.
    """
    assert 0 < n <= pool_size, f"n={n} must be between 1 and pool size {pool_size}"
    return np.random.default_rng(1000 + repeat).permutation(pool_size)[:n].tolist()


def create_datasets(fold, test_split, seed=None):
    """
    Create train, val, and test datasets from a fold.
    
    Args:
        fold: tuple of (train_imgs, train_masks, val_imgs, val_masks)
        test_split: tuple of (test_imgs, test_masks)
        seed: optional int for the training augmentations (see OCTADataset).
              Val/test have no randomness, so they ignore it.
    
    Returns:
        train_dataset, val_dataset, test_dataset
    """
    train_imgs, train_masks, val_imgs, val_masks = fold
    test_imgs, test_masks = test_split
    
    train_dataset = OCTADataset(train_imgs, train_masks, augment=True, seed=seed)
    val_dataset = OCTADataset(val_imgs, val_masks, augment=False)
    test_dataset = OCTADataset(test_imgs, test_masks, augment=False)
    
    return train_dataset, val_dataset, test_dataset

def _rose1_svc(image_root):
    """ROSE-1 SVC official split (30 train / 9 test). Images come from
    `image_root` (raw or preprocessed copy); masks always come from the raw
    ROSE-1 ground truth. Files are matched by sorted filename."""
    from paths import ROSE1_ROOT
    gt = Path(ROSE1_ROOT) / "SVC"
    img = Path(image_root)
    train_imgs  = sorted((img / "train/img").glob("*.tif"))
    test_imgs   = sorted((img / "test/img").glob("*.tif"))
    train_masks = sorted((gt / "train/gt").glob("*.tif"))
    test_masks  = sorted((gt / "test/gt").glob("*.tif"))
    # Images and masks are paired by sorted order (as the ablation always did),
    # so the counts must match. Warn if the filenames differ, in case of mispairing.
    for a, b in ((train_imgs, train_masks), (test_imgs, test_masks)):
        assert len(a) == len(b) > 0, f"{len(a)} images vs {len(b)} masks under {img}"
        if [p.stem for p in a] != [p.stem for p in b]:
            print(f"WARNING: image and mask filenames differ under {img}; "
                  f"first pair: {a[0].name} / {b[0].name}", flush=True)
    return train_imgs, train_masks, test_imgs, test_masks


def get_split(name):
    """Return (train_imgs, train_masks, test_imgs, test_masks) for a dataset name.

    Scripts select data by these names so no script needs a hardcoded path
    (paths live in src/paths.py). Test sets are fixed; see CLAUDE.md.

      rose1_raw         ROSE-1 SVC, original images
      rose1_prep        ROSE-1 SVC, CLAHE + median copy in data/preprocessed/
      octa500_3mm_cap   OCTA-500 3 mm, GT_Capillary (model-generated labels!)
      octa500_6mm_lv    OCTA-500 6 mm, GT_LargeVessel (manual)
    """
    from paths import ROSE1_ROOT, PREPROCESSED_ROOT
    if name == "rose1_raw":
        return _rose1_svc(Path(ROSE1_ROOT) / "SVC")
    if name == "rose1_prep":
        return _rose1_svc(Path(PREPROCESSED_ROOT) / "SVC")
    if name == "octa500_3mm_cap":
        return get_octa500_split()
    if name == "octa500_6mm_lv":
        return get_octa500_largevessel_6mm()
    raise ValueError(f"Unknown dataset '{name}'. Options: rose1_raw, rose1_prep, "
                     "octa500_3mm_cap, octa500_6mm_lv")


def get_octa500_split(test_size=40, random_state=42):
    """
    OCTA-500 3mm split (capillary GT).
    Every notebook uses the SAME held-out test set (fixed random_state).
    Returns four lists of Path: train_imgs, train_masks, test_imgs, test_masks
    """
    # EDIT ME: path to your local copy of OCTA-500 (see docs/notes.md for layout).
    base   = Path("/files22_lrsresearch/ENG_Lee-Lab_Shared/group/data/public/OCTA_500")
    proj   = base / "OCTA_3mm/Projection Maps/OCTA(ILM_OPL)"
    labels = base / "Label/Label/GT_Capillary"
    ids   = [str(i) for i in range(10301, 10501)]
    imgs  = [proj   / f"{i}.bmp" for i in ids]
    masks = [labels / f"{i}.bmp" for i in ids]
    train_imgs, test_imgs, train_masks, test_masks = train_test_split(
        imgs, masks, test_size=test_size, random_state=random_state)
    return train_imgs, train_masks, test_imgs, test_masks

def get_octa500_largevessel_6mm(test_size=60, random_state=42):
    """OCTA-500 6mm, MANUAL large-vessel GT (IDs 10001-10300, 400x400).
    Matches ARIAS field of view (~6mm). Returns train_imgs, train_masks,
    test_imgs, test_masks."""
    # EDIT ME: path to your local copy of OCTA-500 (see docs/notes.md for layout).
    base   = Path("/files22_lrsresearch/ENG_Lee-Lab_Shared/group/data/public/OCTA_500")
    proj   = base / "OCTA_6mm/Projection Maps/OCTA(ILM_OPL)"   # VERIFY folder name
    labels = base / "Label/Label/GT_LargeVessel"                # VERIFY 10001 range exists here
    ids    = [str(i) for i in range(10001, 10301)]
    imgs   = [proj   / f"{i}.bmp" for i in ids]
    masks  = [labels / f"{i}.bmp" for i in ids]
    train_imgs, test_imgs, train_masks, test_masks = train_test_split(
        imgs, masks, test_size=test_size, random_state=random_state)
    return train_imgs, train_masks, test_imgs, test_masks

