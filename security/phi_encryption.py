from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from cryptography.fernet import InvalidToken

from security.key_manager import SecurityError


def encrypt_frame(frame, keys):
    return keys.cipher.encrypt(frame.to_csv(index=False).encode("utf-8"))


def decrypt_bytes(token, keys):
    try:
        return keys.cipher.decrypt(token)
    except InvalidToken:
        raise SecurityError("The protected HSS data failed authentication. Check the configured key.") from None


def read_csv(payload):
    if len(payload) > 15_000_000:
        raise ValueError("CSV input exceeds the 15 MB limit.")
    try:
        return pd.read_csv(BytesIO(payload), dtype="string", encoding="utf-8-sig")
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeError):
        raise ValueError("The upload must be a nonempty, well-formed UTF-8 CSV.") from None


def decrypt_frame(token, keys):
    return read_csv(decrypt_bytes(token, keys))


def write_bytes(path, contents):
    """Replace one file atomically without ever staging plaintext HSS records."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        stage = Path(temporary.name)
        temporary.write(contents)
    try:
        stage.replace(path)
    finally:
        stage.unlink(missing_ok=True)
