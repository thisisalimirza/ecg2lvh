"""
PyTorch Dataset for PTB-XL ECG Data
===================================

This module provides data loading functionality for the PTB-XL ECG dataset
used in LVH (Left Ventricular Hypertrophy) detection.

Key Components:
---------------
1. PTBXLDataset: PyTorch Dataset class for loading ECG signals
2. load_and_prepare_metadata: Loads and parses the PTB-XL metadata
3. split_by_patient: Patient-level stratified train/val/test splitting
4. create_data_loaders: Factory function for creating DataLoaders

Important Design Decisions:
---------------------------
- Patient-level splitting prevents data leakage
- Z-score normalization per ECG lead
- Data augmentation only applied during training
- Class weights computed for handling imbalance

Note on Security:
-----------------
Uses ast.literal_eval() which is SAFE - it only parses Python literals
(strings, numbers, tuples, lists, dicts, booleans, None) and cannot execute
arbitrary code unlike eval().

Usage:
------
    from dataset import create_data_loaders

    train_loader, val_loader, test_loader, pos_weight = create_data_loaders(
        data_dir="./ptb-xl-dataset",
        batch_size=32,
        sampling_rate=500
    )

    # Iterate through batches
    for signals, labels in train_loader:
        # signals: (batch, 12, 5000) - 12 leads, 10 seconds @ 500Hz
        # labels: (batch, 1) - binary LVH label
        pass
"""

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import wfdb
import ast
from pathlib import Path
from typing import Tuple, Optional, List
from sklearn.model_selection import train_test_split


class PTBXLDataset(Dataset):
    """
    PyTorch Dataset for PTB-XL ECG signals.

    This dataset class handles:
    1. Loading ECG signals from WFDB format files
    2. Extracting binary LVH labels from SCP codes
    3. Z-score normalization of signals
    4. Data augmentation for training

    The 12 standard ECG leads are:
    - Limb leads: I, II, III
    - Augmented limb leads: aVR, aVL, aVF
    - Precordial (chest) leads: V1, V2, V3, V4, V5, V6

    Attributes:
        data_dir: Path to PTB-XL dataset
        ecg_ids: List of ECG record IDs in this split
        metadata: DataFrame with ECG metadata
        sampling_rate: Signal sampling rate (100 or 500 Hz)
        normalize: Whether to apply z-score normalization
        augment: Whether to apply data augmentation
        labels: Pre-computed binary labels array
    """

    # Standard 12-lead ECG names (in order as stored in PTB-XL)
    LEAD_NAMES = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']

    def __init__(
        self,
        data_dir: str,
        ecg_ids: List[int],
        metadata_df: pd.DataFrame,
        sampling_rate: int = 500,
        normalize: bool = True,
        augment: bool = False
    ):
        """
        Initialize the dataset.

        Args:
            data_dir: Path to PTB-XL dataset directory containing records500/
            ecg_ids: List of ECG IDs to include (from train/val/test split)
            metadata_df: Full metadata DataFrame (must have scp_codes parsed)
            sampling_rate: 100 or 500 Hz (500 recommended for better resolution)
            normalize: If True, apply z-score normalization per lead
            augment: If True, apply random augmentations (for training only)
        """
        self.data_dir = Path(data_dir)
        self.ecg_ids = ecg_ids
        self.metadata = metadata_df.loc[ecg_ids].copy()
        self.sampling_rate = sampling_rate
        self.normalize = normalize
        self.augment = augment

        # ============================================================
        # Pre-compute Labels
        # ============================================================
        # Convert SCP codes to binary LVH labels
        # A sample is positive if 'LVH' appears in its scp_codes dictionary
        self.labels = self.metadata['scp_codes'].apply(
            lambda x: 1.0 if 'LVH' in x else 0.0
        ).values.astype(np.float32)

        # Select filename column based on sampling rate
        # PTB-XL provides both 100Hz (_lr) and 500Hz (_hr) versions
        self.filename_col = 'filename_hr' if sampling_rate == 500 else 'filename_lr'

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.ecg_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Load and return a single ECG sample.

        This method is called by the DataLoader to fetch individual samples.

        Args:
            idx: Index of the sample to load

        Returns:
            Tuple of:
            - signal: Tensor of shape (12, seq_len) - 12 ECG leads
            - label: Tensor of shape (1,) - binary LVH label (0 or 1)

        Note:
            The signal is transposed from (seq_len, 12) to (12, seq_len)
            to match PyTorch's Conv1d expected format: (batch, channels, length)
        """
        # Get metadata for this sample
        ecg_id = self.ecg_ids[idx]
        row = self.metadata.loc[ecg_id]

        # ============================================================
        # Step 1: Load ECG Signal
        # ============================================================
        signal = self._load_signal(row[self.filename_col])

        # ============================================================
        # Step 2: Normalize (Optional)
        # ============================================================
        if self.normalize:
            signal = self._normalize_signal(signal)

        # ============================================================
        # Step 3: Augment (Training Only)
        # ============================================================
        if self.augment:
            signal = self._augment_signal(signal)

        # ============================================================
        # Step 4: Convert to Tensors
        # ============================================================
        # Transpose: (seq_len, 12) -> (12, seq_len) for Conv1d
        signal_tensor = torch.from_numpy(signal.T).float()
        label_tensor = torch.tensor([self.labels[idx]], dtype=torch.float32)

        return signal_tensor, label_tensor

    def _load_signal(self, filename: str) -> np.ndarray:
        """
        Load ECG signal from WFDB format.

        PTB-XL stores signals in PhysioNet's WFDB format:
        - .hea file: Header with metadata
        - .dat file: Binary signal data

        Args:
            filename: Relative path from metadata (e.g., 'records100/00000/00001_lr')

        Returns:
            NumPy array of shape (seq_len, 12)
            - seq_len: 1000 for 100Hz (10 sec * 100), 5000 for 500Hz (10 sec * 500)
        """
        # Adjust path based on sampling rate
        if self.sampling_rate == 500:
            filepath = self.data_dir / filename.replace('records100', 'records500').replace('_lr', '_hr')
        else:
            filepath = self.data_dir / filename

        # Load using wfdb library
        record = wfdb.rdrecord(str(filepath))
        return record.p_signal  # Physical signal values in mV

    def _normalize_signal(self, signal: np.ndarray) -> np.ndarray:
        """
        Z-score normalization applied independently to each ECG lead.

        Why per-lead normalization?
        - Different leads measure different orientations of cardiac electrical activity
        - Lead amplitudes vary significantly (e.g., V5/V6 typically larger than limb leads)
        - Normalizing each lead independently ensures consistent scale

        Formula:
            z = (x - μ) / σ
        where μ and σ are computed along the time axis for each lead

        Args:
            signal: Raw signal of shape (seq_len, 12)

        Returns:
            Normalized signal of shape (seq_len, 12) with mean≈0, std≈1 per lead
        """
        mean = signal.mean(axis=0, keepdims=True)  # Shape: (1, 12)
        std = signal.std(axis=0, keepdims=True)    # Shape: (1, 12)

        # Handle flat signals (std=0) to prevent division by zero
        std = np.where(std == 0, 1, std)

        return (signal - mean) / std

    def _augment_signal(self, signal: np.ndarray) -> np.ndarray:
        """
        Apply random augmentations to the ECG signal.

        Augmentations are designed to simulate realistic variations:
        1. Amplitude scaling: Electrode contact quality varies
        2. Gaussian noise: Electrical interference
        3. Temporal shift: Slight timing variations

        All augmentations are applied with probability < 1 to preserve
        some original samples and increase diversity.

        Args:
            signal: Input signal of shape (seq_len, 12)

        Returns:
            Augmented signal of shape (seq_len, 12)
        """
        # ============================================================
        # Augmentation 1: Random Amplitude Scaling
        # ============================================================
        # Simulates variation in electrode contact quality
        # Range [0.8, 1.2] keeps signal within realistic bounds
        if np.random.random() < 0.5:
            scale = np.random.uniform(0.8, 1.2)
            signal = signal * scale

        # ============================================================
        # Augmentation 2: Gaussian Noise
        # ============================================================
        # Simulates electrical interference/noise
        # Small σ (0.01-0.05) adds noise without obscuring signal
        if np.random.random() < 0.5:
            noise_std = np.random.uniform(0.01, 0.05)
            noise = np.random.normal(0, noise_std, signal.shape)
            signal = signal + noise

        # ============================================================
        # Augmentation 3: Temporal Shift (Circular)
        # ============================================================
        # Simulates timing variation in recording start
        # Circular shift preserves all data (no truncation)
        # ±10% shift = ±0.5 seconds at 500Hz
        if np.random.random() < 0.3:
            shift = np.random.randint(-signal.shape[0] // 10, signal.shape[0] // 10)
            signal = np.roll(signal, shift, axis=0)

        return signal

    def get_class_weights(self) -> torch.Tensor:
        """
        Calculate positive class weight for handling class imbalance.

        The weight is computed as the ratio of negative to positive samples:
            pos_weight = n_negative / n_positive

        This weight is used in BCEWithLogitsLoss to upweight the minority class,
        making the model penalize missing a positive case more heavily.

        Example:
            If 10% are positive: pos_weight = 90/10 = 9.0
            Loss for missing a positive is 9x higher than false alarm

        Returns:
            Tensor of shape (1,) containing the positive class weight
        """
        n_positive = self.labels.sum()
        n_negative = len(self.labels) - n_positive

        pos_weight = n_negative / n_positive

        return torch.tensor([pos_weight], dtype=torch.float32)

    def get_label_distribution(self) -> dict:
        """
        Get label distribution statistics for this dataset split.

        Returns:
            Dictionary with:
            - total: Total number of samples
            - positive (LVH): Number of LVH-positive samples
            - negative (non-LVH): Number of LVH-negative samples
            - positive_ratio: Fraction of positive samples
        """
        n_positive = int(self.labels.sum())
        n_negative = len(self.labels) - n_positive
        return {
            'total': len(self.labels),
            'positive (LVH)': n_positive,
            'negative (non-LVH)': n_negative,
            'positive_ratio': n_positive / len(self.labels)
        }


def load_and_prepare_metadata(data_dir: str) -> pd.DataFrame:
    """
    Load PTB-XL metadata and parse SCP diagnostic codes.

    The metadata CSV contains:
    - ecg_id: Unique identifier for each ECG
    - patient_id: Patient identifier (important for splitting)
    - age, sex, height, weight: Demographics
    - scp_codes: String representation of diagnostic codes dictionary
    - filename_lr, filename_hr: Paths to 100Hz and 500Hz signals

    The scp_codes column is stored as a string representation of a Python
    dictionary. We parse it using ast.literal_eval (safe for literals).

    Args:
        data_dir: Path to PTB-XL dataset directory

    Returns:
        DataFrame indexed by ecg_id with parsed scp_codes
    """
    data_path = Path(data_dir)
    csv_path = data_path / 'ptbxl_database.csv'

    # Load CSV with ecg_id as index
    df = pd.read_csv(csv_path, index_col='ecg_id')

    # Parse scp_codes from string to dictionary
    # Example: "{'NORM': 100.0, 'SR': 0.0}" -> {'NORM': 100.0, 'SR': 0.0}
    # ast.literal_eval is SAFE - only parses literals, cannot execute code
    df['scp_codes'] = df['scp_codes'].apply(lambda x: ast.literal_eval(x))

    return df


def split_by_patient(
    metadata_df: pd.DataFrame,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42
) -> Tuple[List[int], List[int], List[int]]:
    """
    Split ECG IDs into train/val/test sets by PATIENT ID.

    Why patient-level splitting?
    ----------------------------
    This is CRITICAL for valid evaluation. Without it:
    - Same patient's ECGs could appear in both train and test
    - Model learns patient-specific patterns, not general LVH patterns
    - Performance is artificially inflated (data leakage)

    With patient-level splitting:
    - All ECGs from one patient stay in the same split
    - Model must generalize to unseen patients
    - Test performance reflects real-world deployment

    Procedure:
    ----------
    1. Group ECGs by patient_id
    2. Determine LVH status for each patient (positive if ANY ECG has LVH)
    3. Stratified split of patients (maintains LVH ratio in each split)
    4. Map patient IDs back to ECG IDs

    Args:
        metadata_df: DataFrame with patient_id and scp_codes columns
        test_size: Fraction of patients for test set (default 15%)
        val_size: Fraction of patients for validation set (default 15%)
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (train_ecg_ids, val_ecg_ids, test_ecg_ids)
    """
    # ============================================================
    # Step 1: Get Patient-Level LVH Status
    # ============================================================
    # A patient is considered LVH-positive if ANY of their ECGs has LVH
    # This is for stratification purposes
    patient_info = metadata_df.groupby('patient_id').agg({
        'scp_codes': lambda x: any('LVH' in codes for codes in x)
    }).reset_index()
    patient_info.columns = ['patient_id', 'has_lvh']

    patients = patient_info['patient_id'].values
    patient_labels = patient_info['has_lvh'].values.astype(int)

    # ============================================================
    # Step 2: First Split - Separate Test Set
    # ============================================================
    # Stratified split ensures LVH ratio is preserved
    patients_trainval, patients_test, labels_trainval, _ = train_test_split(
        patients, patient_labels,
        test_size=test_size,
        stratify=patient_labels,
        random_state=random_state
    )

    # ============================================================
    # Step 3: Second Split - Separate Validation from Training
    # ============================================================
    # Adjust val_size relative to remaining data after test split
    # Example: val=0.15, test=0.15 -> relative = 0.15 / 0.85 ≈ 0.176
    relative_val_size = val_size / (1 - test_size)
    patients_train, patients_val, _, _ = train_test_split(
        patients_trainval, labels_trainval,
        test_size=relative_val_size,
        stratify=labels_trainval,
        random_state=random_state
    )

    # ============================================================
    # Step 4: Convert Patient IDs to ECG IDs
    # ============================================================
    def get_ecg_ids_for_patients(patient_ids):
        """Get all ECG IDs belonging to a set of patients."""
        mask = metadata_df['patient_id'].isin(patient_ids)
        return metadata_df[mask].index.tolist()

    train_ids = get_ecg_ids_for_patients(patients_train)
    val_ids = get_ecg_ids_for_patients(patients_val)
    test_ids = get_ecg_ids_for_patients(patients_test)

    return train_ids, val_ids, test_ids


def create_data_loaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    sampling_rate: int = 500,
    random_state: int = 42
) -> Tuple[DataLoader, DataLoader, DataLoader, torch.Tensor]:
    """
    Create train, validation, and test DataLoaders.

    This is the main factory function for data loading. It:
    1. Loads and parses PTB-XL metadata
    2. Performs patient-level stratified splitting
    3. Creates Dataset objects with appropriate settings
    4. Wraps Datasets in DataLoaders for batching

    Args:
        data_dir: Path to PTB-XL dataset directory
        batch_size: Number of samples per batch
        num_workers: Number of parallel data loading workers
        sampling_rate: ECG sampling rate (100 or 500 Hz)
        random_state: Random seed for reproducibility

    Returns:
        Tuple of:
        - train_loader: DataLoader for training (shuffled, augmented)
        - val_loader: DataLoader for validation
        - test_loader: DataLoader for testing
        - pos_weight: Class weight tensor for loss function
    """
    # ============================================================
    # Load Metadata
    # ============================================================
    print("Loading metadata...")
    metadata_df = load_and_prepare_metadata(data_dir)

    # ============================================================
    # Split by Patient
    # ============================================================
    print("Splitting data by patient ID...")
    train_ids, val_ids, test_ids = split_by_patient(
        metadata_df, random_state=random_state
    )

    # ============================================================
    # Create Datasets
    # ============================================================
    print("Creating datasets...")

    # Training dataset: normalization + augmentation
    train_dataset = PTBXLDataset(
        data_dir, train_ids, metadata_df,
        sampling_rate=sampling_rate,
        normalize=True,
        augment=True  # Only augment training data
    )

    # Validation dataset: normalization only (no augmentation)
    val_dataset = PTBXLDataset(
        data_dir, val_ids, metadata_df,
        sampling_rate=sampling_rate,
        normalize=True,
        augment=False
    )

    # Test dataset: normalization only (no augmentation)
    test_dataset = PTBXLDataset(
        data_dir, test_ids, metadata_df,
        sampling_rate=sampling_rate,
        normalize=True,
        augment=False
    )

    # ============================================================
    # Print Statistics
    # ============================================================
    print("\n" + "=" * 50)
    print("Dataset Split Statistics")
    print("=" * 50)
    for name, ds in [('Train', train_dataset), ('Val', val_dataset), ('Test', test_dataset)]:
        dist = ds.get_label_distribution()
        print(f"\n{name}:")
        print(f"  Total samples: {dist['total']:,}")
        print(f"  LVH positive:  {dist['positive (LVH)']:,} ({100*dist['positive_ratio']:.2f}%)")
        print(f"  LVH negative:  {dist['negative (non-LVH)']:,}")

    # Get class weights from training set
    pos_weight = train_dataset.get_class_weights()
    print(f"\nPositive class weight: {pos_weight.item():.2f}")

    # ============================================================
    # Create DataLoaders
    # ============================================================
    # Note: pin_memory is set True but will be ignored on MPS devices

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,      # Randomize order each epoch
        num_workers=num_workers,
        pin_memory=True,   # Faster transfer to GPU
        drop_last=True     # Drop incomplete final batch for stable BatchNorm
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,     # Keep order consistent for reproducibility
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,     # Keep order consistent
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader, pos_weight


# ============================================================
# Quick Test / Demo
# ============================================================
if __name__ == "__main__":
    """
    Test the data loading pipeline.

    Run this file directly to verify data loading works:
        python dataset.py
    """
    DATA_DIR = "./ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"

    # Test data loading with single worker for debugging
    train_loader, val_loader, test_loader, pos_weight = create_data_loaders(
        DATA_DIR,
        batch_size=32,
        num_workers=0,  # 0 for debugging (single process)
        sampling_rate=500
    )

    # Test loading a batch
    print("\n" + "=" * 50)
    print("Testing batch loading...")
    print("=" * 50)

    signals, labels = next(iter(train_loader))

    print(f"\nBatch signal shape: {signals.shape}")  # Expected: (32, 12, 5000)
    print(f"Batch labels shape: {labels.shape}")     # Expected: (32, 1)
    print(f"Label distribution in batch: {labels.sum().item():.0f} positive / {len(labels)} total")

    print(f"\nSignal statistics (should be normalized):")
    print(f"  Min:  {signals.min().item():.3f}")
    print(f"  Max:  {signals.max().item():.3f}")
    print(f"  Mean: {signals.mean().item():.3f} (should be ~0)")
    print(f"  Std:  {signals.std().item():.3f} (should be ~1)")
