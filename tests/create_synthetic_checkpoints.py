"""Create disposable, untrained checkpoint fixtures for the container test suite."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from config import BASE_FILTERS, CHECKPOINT_DIR, EXPERIMENTS, NUM_CLASSES
from models.attention_unet import AttentionUNet
from models.unet import UNet


def main():
    destination = Path(CHECKPOINT_DIR)
    destination.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    for model_id, spec in EXPERIMENTS.items():
        architecture = UNet if spec['model'] == 'unet' else AttentionUNet
        model = architecture(
            in_channels=spec['in_channels'],
            num_classes=NUM_CLASSES,
            base_filters=BASE_FILTERS,
        )
        # Exclusive creation prevents an accidental run from replacing trained weights.
        with (destination / f'{model_id}_best.pth').open('xb') as handle:
            torch.save({'model_state_dict': model.state_dict(), 'epoch': 0}, handle)
    print('Created four untrained checkpoints for integration tests.')


if __name__ == '__main__':
    main()
