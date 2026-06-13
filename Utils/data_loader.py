import os
import pandas as pd


def load_vibration_file(filepath):
    """
    Load a multivariate vibration signal file.

    Parameters
    ----------
    filepath : str
        Path to the vibration .txt file

    Returns
    -------
    np.ndarray
        Array of shape (num_samples, num_sensors)
    """
  # NEW — replace with this
    df = pd.read_csv(
    filepath,
    header=None,
    sep=r'\s+',
    engine='python'
    )
    return df.values


def load_dataset(folder_path, condition_label):
    """
    Load all vibration files from a folder.

    Parameters
    ----------
    folder_path : str
        Path to folder containing vibration files
    condition_label : str
        'healthy' or 'broken'

    Returns
    -------
    list of dict
        Each dict contains signal data and metadata
    """
    dataset = []

    for fname in sorted(os.listdir(folder_path)):
        fpath = os.path.join(folder_path, fname)
        signal = load_vibration_file(fpath)

        dataset.append({
            "signal": signal,
            "condition": condition_label,
            "filename": fname,
            "num_samples": signal.shape[0],
            "num_sensors": signal.shape[1]
        })

    return dataset
