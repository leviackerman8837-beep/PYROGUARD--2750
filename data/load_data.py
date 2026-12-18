# reads the data from doi:10.5281/zenodo.21043249

# Preprocessed thermocouple measurements (TC0-TC11) from brake tribometer
# experiments, for reconstructing biased/missing sensor signals (211 sequences).
# TCs are installed on a square pin (10 mm x 10 mm) pressed against a rotating disc.
#  The data is stored in a NumPy .npz file with the following arrays:
#  - data: shape (211, 532, 12), the thermocouple measurements
#  - mask: shape (211, 532), binary mask indicating valid measurements
#  - feature_names: shape (12,), names of the thermocouples
#  - seq_ids: shape (211,), sequence IDs [0, ..., 8]

# Author: Michal Brzosko, TU Berlin, michal.brzosko@tu-berlin.de

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

DATA_PATH = Path(__file__).parent / "experimental_pin_temperature_dataset.npz"


def load_dataset(path=DATA_PATH):
    """Load the dataset .npz file (must sit next to this script by default).

    Returns an NpzFile with arrays: data (211, 532, 12) in Kelvin,
    mask (211, 532), feature_names (12,), seq_ids (211,).
    """
    return np.load(path, allow_pickle=True)


def plot_sequence(data, sample_idx):
    """Plot all 12 channels of a single sequence, with mask shaded gray and
    sample as the title."""
    channels = data["data"][sample_idx]        # shape: (532, 12)
    mask = data["mask"][sample_idx]            # shape: (532,)
    feature_names = data["feature_names"]
    time = np.arange(channels.shape[0])
    sequence_id = data["seq_ids"][sample_idx]

    _, ax = plt.subplots(figsize=(12, 6))

    # Shade masked (invalid/missing) regions gray.
    ax.fill_between(time, 0, 1, where=(mask == 0),
                     color="gray", alpha=0.3, transform=ax.get_xaxis_transform(), label="mask")

    for ch in range(channels.shape[1]):
        ax.plot(time, channels[:, ch], label=str(feature_names[ch]))

    ax.set_xlabel("Time step")
    ax.set_ylabel("Temperature (K)")
    ax.set_ylim(bottom=273.15)  # 0 °C
    ax.set_title(f"Sample: {sample_idx}, Sequence ID: {sequence_id}")
    ax.legend(loc="upper right", ncol=2, fontsize="small")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    data = load_dataset()

    print("Arrays in file:", data.files)
    for key in data.files:
        arr = data[key]
        print(f"\n{key}: shape={arr.shape}, dtype={arr.dtype}")

    # choose a sample to plot (0-based index, up to 210)
    sample_idx = 2 # out of 211
    plot_sequence(data, sample_idx)
