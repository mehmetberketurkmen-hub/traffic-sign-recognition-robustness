import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from test_corruptions import (
    CorruptedGTSRB,
    CORRUPTIONS,
    MODELS_TO_TEST,
    MODEL_CHECKPOINTS,
    BASE_DIR,
    DATA_DIR,
    BATCH_SIZE
)


def verify_checkpoints():
    print("Checking checkpoint paths:")
    for model_name in MODELS_TO_TEST:
        path = MODEL_CHECKPOINTS[model_name]
        assert os.path.isfile(path), f"Missing checkpoint: {path}"
        rel_path = os.path.relpath(path, BASE_DIR).replace('\\', '/')
        print(f"  OK - {model_name}: {rel_path}")


def verify_repeated_generation():
    print("\nChecking repeated corruption generation:")
    sample_indices = [0, 100, 1000]
    for c_name in CORRUPTIONS:
        for sev in [1, 3, 5]:
            ds_first = CorruptedGTSRB(root=DATA_DIR, split='test', corruption_name=c_name, severity=sev)
            ds_second = CorruptedGTSRB(root=DATA_DIR, split='test', corruption_name=c_name, severity=sev)
            for idx in sample_indices:
                img_a, label_a, _ = ds_first[idx]
                _ = np.random.rand(10)
                img_b, label_b, _ = ds_second[idx]
                max_diff = torch.max(torch.abs(img_a - img_b)).item()
                assert label_a == label_b and torch.equal(img_a, img_b), f"Mismatch at {c_name} sev {sev} idx {idx}"
        print(f"  OK - {c_name} (severities 1, 3, 5): max pixel diff = 0.0")


def verify_cross_model_inputs():
    print("\nChecking identical inputs across all three models:")
    reference_batch = None
    for model_name in MODELS_TO_TEST:
        ds = CorruptedGTSRB(root=DATA_DIR, split='test', corruption_name='gaussian_noise', severity=3)
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        batch_images, batch_labels, batch_indices = next(iter(loader))
        if reference_batch is None:
            reference_batch = (batch_images, batch_labels, batch_indices)
        else:
            ref_images, ref_labels, ref_indices = reference_batch
            assert torch.equal(batch_images, ref_images), f"Image mismatch for {model_name}"
            assert torch.equal(batch_labels, ref_labels), f"Label mismatch for {model_name}"
            assert torch.equal(batch_indices, ref_indices), f"Index mismatch for {model_name}"
        print(f"  OK - {model_name} received identical batch (shape {tuple(batch_images.shape)})")


if __name__ == "__main__":
    verify_checkpoints()
    verify_repeated_generation()
    verify_cross_model_inputs()
    print("\nALL REPRODUCIBILITY CHECKS PASSED.")