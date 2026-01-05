from Crypto.Hash import SHA256
import base64
from Crypto.Cipher import AES
from Crypto.Protocol.KDF import PBKDF2
import os
import sys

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

def encrypt_password(encrypted_text) -> str:
    UTF_ENCODING = "utf-8"
    p_phrase = "my-secure-passphrase"
    salt = "my-salt-1234"
    key = derive_key(p_phrase, salt)
    nonce = os.urandom(12)
    cipher = AES.new(key, AES.MODE_GCM, nonce=nonce)
    encrypted_bytes, tag = cipher.encrypt_and_digest(encrypted_text.encode())

    encrypted_data = nonce + encrypted_bytes + tag

    return base64.b64encode(encrypted_data).decode(UTF_ENCODING)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python encrypt_text.py <text_to_encrypt>")
        print("Example: python encrypt_text.py '0.0.0.0'")
        sys.exit(1)
    
    text_to_encrypt = sys.argv[1]
    encrypted_text = encrypt_password(text_to_encrypt)
    print(f"Original text: {text_to_encrypt}")
    print(f"Encrypted text: {encrypted_text}")