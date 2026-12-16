import hmac


def pseudonymize(identifier, secret):
    return hmac.digest(secret, identifier.encode("utf-8"), "sha256").hex()
