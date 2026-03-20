"""Dataset utilities for IMDB sentiment analysis."""

from datasets import DatasetDict, load_dataset


def load_imdb_dataset() -> DatasetDict:
    """Load IMDB dataset from Hugging Face Datasets."""
    return load_dataset("imdb")
