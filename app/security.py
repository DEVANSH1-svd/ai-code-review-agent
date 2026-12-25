import hashlib
import hmac


def verify_signature(body: bytes, secret: str, header: str | None) -> bool:
    """Check GitHub's X-Hub-Signature-256 header against the raw body."""
    if not header:
        return False
    expected = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    # compare_digest takes constant time, so timing does not leak the signature
    return hmac.compare_digest(expected.encode(), header.encode())
