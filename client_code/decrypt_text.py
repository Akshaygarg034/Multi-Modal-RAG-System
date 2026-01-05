try:
    from Crypto.Hash import SHA256
    from Crypto.Cipher import AES
    from Crypto.Protocol.KDF import PBKDF2
    CRYPTO_AVAILABLE = True
except ImportError:
    try:
        # Alternative import for pycryptodome
        from Cryptodome.Hash import SHA256
        from Cryptodome.Cipher import AES
        from Cryptodome.Protocol.KDF import PBKDF2
        CRYPTO_AVAILABLE = True
    except ImportError:
        print("Error: pycryptodome is not installed. Please install it with: pip install pycryptodome")
        CRYPTO_AVAILABLE = False

import base64
import os
import sys

if not CRYPTO_AVAILABLE:
    sys.exit(1)

def derive_key(passphrase, salt):
    return PBKDF2(passphrase, salt, dkLen=16, count=10000, hmac_hash_module=SHA256)

def pkcs7_unpad(data):
    pad_length = data[-1]
    if pad_length < 1 or pad_length > 16:
        raise ValueError("Invalid padding length")
    return data[:-pad_length]

def pad(s: str) -> bytes:
    pad_len = 16 - (len(s) % 16)
    return s.encode() + bytes([pad_len] * pad_len)

def decrypt_password(encrypted_text):
    UTF_ENCODING = "utf-8"
    p_phrase = "my-secure-passphrase"
    salt = "my-salt-1234"
    key = derive_key(p_phrase, salt.encode())
    encrypted_data = base64.b64decode(encrypted_text)
    nonce = encrypted_data[:12]
    encrypted_bytes = encrypted_data[12:-16]
    tag = encrypted_data[-16:]
    cipher = AES.new(key, AES.MODE_GCM, nonce=nonce)
    decrypted_bytes = cipher.decrypt_and_verify(encrypted_bytes, tag)

    return decrypted_bytes.decode(UTF_ENCODING)

if __name__ == "__main__":
    decrypted_text = decrypt_password("UUbRazZFAUvohzz7ATWL85XVgyKO9cec3ke79bIpv7mg")
    print(decrypted_text)