from cryptography.hazmat.primitives import serialization, hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa
import base64
import os
from constant import ENV_PATH_KEY, MAIN_ENV_FILE_PATH, ENCRYPTED_MESSAGE_FILE, \
    CONFIG_FILE_PATH_KEY, MAIN_CONFIG_FILE_PATH_FOR_TEST, OUTPUT, PEM_FILE_SAVE_PATH, JWT_LOG
from pathlib import Path
import configparser
from logger_config import Logger
from config_loader import load_config
api_config = load_config()
logger = Logger(__name__, log_file=os.path.join(api_config["OUTPUT"]["LOG_FOLDER_PATH"],JWT_LOG)).get_logger()

def encrypt_message(public_key_pem, message):
    public_key = serialization.load_pem_public_key(public_key_pem)

    encrypted_message = public_key.encrypt(
        message.encode(),
        padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None)
    )

    return encrypted_message


def generate_rsa_keys():
    private_key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
    )
    public_key = private_key.public_key()

    # Serialize the private key
    private_key_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.TraditionalOpenSSL,
        encryption_algorithm=serialization.NoEncryption()
    )

    # Serialize the public key
    public_key_pem = public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo
    )

    return private_key_pem, public_key_pem


def key_generator():
    try:
        private_key_pem, public_key_pem = generate_rsa_keys()
        return {
            "PRIVATE_KEY_PEM": private_key_pem.decode(),
            "PUBLIC_KEY_PEM": public_key_pem
        }
    except Exception as ex:
        raise RuntimeError("FAILED !!! ", ex)

#This new method added this basically converts the message into base64, it then adds the header necessary for pem 
#file requirment then stores it in encrypted_message.pem
def generate_pem_file(public_key, message, encrypted_message_pem_file):
    try:
        encrypted_message = encrypt_message(public_key, message)
        encoded_encrypted = base64.encodebytes(encrypted_message).decode()
        pem_content = (
            "-----BEGIN ENCRYPTED MESSAGE-----\n"
            + encoded_encrypted
            + "-----END ENCRYPTED MESSAGE-----\n"
        )

        with open(encrypted_message_pem_file, "w") as file:
            file.write(pem_content)

        return f"Message encryption successful. Saved in {encrypted_message_pem_file} file."
    except Exception as ex:
        raise RuntimeError("F A I L E D !!!", ex)


def update_or_add_private_key(file_path, private_key):
    """
    Updates or adds the PRIVATE_KEY entry in the specified file.
    If the PRIVATE_KEY entry exists, it is overwritten with the new private key.
    If the PRIVATE_KEY entry does not exist, it is added to a new line at the end of the file.
    """
    key_line = f'PRIVATE_KEY = {private_key}\n'
    if os.path.exists(file_path):
        with open(file_path, "r") as file:
            lines = file.readlines()

        with open(file_path, "w") as file:
            key_found = False
            for line in lines:
                if line.startswith("PRIVATE_KEY"):
                    file.write(key_line)
                    key_found = True
                else:
                    file.write(line)
            if not key_found:
                if lines and not lines[-1].endswith("\n"):
                    file.write("\n")
                file.write(key_line)
    else:
        with open(file_path, "w") as file:
            file.write(key_line)



config_file_path = os.getenv(CONFIG_FILE_PATH_KEY, MAIN_CONFIG_FILE_PATH_FOR_TEST)
def load_config():
    config = {}
    logger.debug(f'Path: {config_file_path}')
    path = Path(config_file_path)
    if not path.exists():
        raise FileNotFoundError(f"The configuration file at {config_file_path} does not exist.")
    if not path.is_file():
        raise IsADirectoryError(f"The path {config_file_path} is a directory, not a file.")

    config = configparser.ConfigParser()
    config.read(path)
    return config

# ---------- Main Execution ----------

MESSAGE = "SYSTEM_TOKEN"

keys = key_generator()
private_key = keys["PRIVATE_KEY_PEM"]
public_key = keys["PUBLIC_KEY_PEM"]

updated_key = private_key.replace("\n", "\\n")[:-2]
config = load_config()
pem_save_file_path = config[OUTPUT][PEM_FILE_SAVE_PATH]
message = generate_pem_file(public_key, MESSAGE, pem_save_file_path)
update_or_add_private_key(MAIN_ENV_FILE_PATH, updated_key)

logger.info(f"\n{message}")
logger.info(f"\nThe private key has been successfully updated in the .env file located at:\n {MAIN_ENV_FILE_PATH}")
