import base64
import binascii
import os
from dataclasses import dataclass, field

from cryptography.fernet import Fernet


class SecurityError(ValueError):
    """A security boundary failure with a public, data-free message."""


@dataclass(frozen=True)
class Keys:
    cipher: Fernet = field(repr=False)
    hmac_secret: bytes = field(repr=False)


def load_keys():
    encryption = os.environ.get("HSS_ENCRYPTION_KEY", "")
    signing = os.environ.get("HSS_HMAC_SECRET", "")
    try:
        raw = base64.b64decode(encryption, altchars=b"-_", validate=True)
        secret = base64.b64decode(signing, altchars=b"-_", validate=True)
        if len(raw) != 32 or len(secret) != 32 or raw == secret:
            raise ValueError
        return Keys(Fernet(encryption), secret)
    except (ValueError, binascii.Error):
        raise SecurityError(
            "Configure distinct valid HSS_ENCRYPTION_KEY and HSS_HMAC_SECRET values before using HSS."
        ) from None
