"""Text normalization, applied identically to documents and queries.

Steps (each switchable in config/preprocessing_config.json):
  1. Unicode normalization (NFC)
  2. zero-width characters -> config["zero_width"]["replace_with"]
  3. Khmer digits ០-៩ -> 0-9 (crawler.core.utils.khmer_digits_to_ascii can be reused)
  4. lowercase Latin letters
Use preprocessing.config.load_config() when `config` is None.
Specified by tests/test_preprocessing.py.
"""


def remove_zero_width(text: str, config: dict | None = None) -> str:
    """Replace every char in config["zero_width"]["chars"] with config["zero_width"]["replace_with"]."""
    raise NotImplementedError("TODO: zero-width handling")


def normalize(text: str, config: dict | None = None) -> str:
    """Apply steps 1-4 above and return the normalized text."""
    raise NotImplementedError("TODO: NFC + zero-width + Khmer digits + lowercase")
