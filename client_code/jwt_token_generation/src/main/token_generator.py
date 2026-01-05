import os
import base64
import traceback
from datetime import datetime, timedelta, timezone
from cryptography.hazmat.primitives import serialization, hashes
from cryptography.hazmat.primitives.asymmetric import padding
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, File, UploadFile
from jose import jwt
from pathlib import Path
import configparser
from constant import ACCESS_TOKEN_EXPIRE_MINUTES, \
    EXP, SUB, ACESS_TOKEN, PRIVATE_KEY, MESSAGE_TOKEN, AUTHENTICATED_USER, DECRYPTION_FAIL_ERROR_MESSAGE, API_ENDPOINT, \
    TOKEN_MISMATCH_ERROR_MESSAGE, S_E_C_R_E_T_KEY, ALGORITHM, ENV_PATH_KEY, MAIN_ENV_FILE_PATH, DEFAULT, JWT_LOG
from logger_config import Logger
from config_loader import load_config
api_config = load_config()
logger = Logger(__name__, log_file=os.path.join(api_config["OUTPUT"]["LOG_FOLDER_PATH"],JWT_LOG)).get_logger()

env_path = Path(os.getenv(ENV_PATH_KEY, MAIN_ENV_FILE_PATH))

"""
EXPECTED CURL FORMAT:
curl -X POST "http://localhost:9012/token" \
-F "file=@cryptographic_modules/resource_files/encrypted_message.pem"
"""
app = FastAPI()
config = {}
config = configparser.ConfigParser()
config.read(env_path)

@app.get("/")
def root():
    return {"message": "API is running"}


@app.post(API_ENDPOINT)
async def token_generator(file: UploadFile = File(...)):
    try:
        pem_content = (await file.read()).decode()

        # Extract Base64-encoded ciphertext from PEM
        lines = pem_content.strip().splitlines()
        logger.debug(f"lines: {lines}")
        start = "-----BEGIN ENCRYPTED MESSAGE-----"
        end = "-----END ENCRYPTED MESSAGE-----"

        if start not in lines or end not in lines:
            raise HTTPException(status_code=400, detail="Invalid PEM format.")

        start_index = lines.index(start) + 1
        end_index = lines.index(end)
        base64_ciphertext = ''.join(lines[start_index:end_index])

        encrypted_data = base64.b64decode(base64_ciphertext)
        logger.debug(f"Length of the encrypted cipher text is  is#####: {len(encrypted_data)}")
        # Load secrets
        (secret_key,
         algorithm,
         access_token_expire_time,
         private_key,
         message_token) = get_info_from_config_file()

        logger.info(f"private key is -----> {private_key}")

        private_key = serialization.load_pem_private_key(
            private_key.encode(),
            password=None,
        )

        decrypted_data = private_key.decrypt(
            encrypted_data,
            padding.OAEP(
                mgf=padding.MGF1(algorithm=hashes.SHA256()),
                algorithm=hashes.SHA256(),
                label=None
            )
        )

        decrypted_str = decrypted_data.decode()

    except Exception:
        error_trace = traceback.format_exc()
        logger.error(f"error is -----> {error_trace}", exc_info=True)
        raise HTTPException(status_code=400, detail=DECRYPTION_FAIL_ERROR_MESSAGE)

    logger.info(f"message_token: {message_token}")
    logger.info(f"decrypted_str: {decrypted_str}")

    if message_token != decrypted_str:
        raise HTTPException(status_code=400, detail=TOKEN_MISMATCH_ERROR_MESSAGE)

    access_token = create_access_token({SUB: AUTHENTICATED_USER}, access_token_expire_time, algorithm, secret_key)
    return {ACESS_TOKEN: access_token}


def create_access_token(data: dict, access_token_expire_time, algorithm, secret_key):
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + timedelta(minutes=access_token_expire_time)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, secret_key, algorithm=algorithm)
    return encoded_jwt


def get_info_from_config_file():
    secret_key = config[DEFAULT][S_E_C_R_E_T_KEY]
    algorithm = config[DEFAULT][ALGORITHM]
    access_token_expire_time = int(config[DEFAULT][ACCESS_TOKEN_EXPIRE_MINUTES])
    private_key = config[DEFAULT][PRIVATE_KEY].replace("\\n", "\n")
    message_token = config[DEFAULT][MESSAGE_TOKEN]
    return secret_key, algorithm, access_token_expire_time, private_key, message_token
