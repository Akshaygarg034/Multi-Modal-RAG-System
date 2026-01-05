from datetime import datetime, timezone
import os 
from jose import jwt, JWTError
from fastapi import  Header, HTTPException, Depends
from pathlib import Path
import configparser
from constant import ALGORITHM, AUTHENTICATED_USER, MAIN_ENV_FILE_PATH, ENV_PATH_KEY, S_E_C_R_E_T_KEY, DEFAULT
env_path = Path(os.getenv(ENV_PATH_KEY, MAIN_ENV_FILE_PATH))



config = {}
config = configparser.ConfigParser()
config.read(env_path)

class ExceptionList:
    TOKEN_INVALID_ERROR = "Token Invalid or not provided in the API call. Please check the authorization token and try again."
    TOKEN_EXPIRED_ERROR = "Token Expired. Please provide the valid token and try again."
    INVALID_USER_ERROR = "The user from the token doesn't match the actual user. Please recheck the token and try again."
    TOKEN_DECODE_FAIL_ERROR = "Failed to decode the token. Please provide the correct token and try again."
 

def verify_jwt_token(authorization: str = Header(None)):
    try:
        check_if_token_valid(authorization)
        token = authorization.split(" ")[1]
        secret_key = config[DEFAULT][S_E_C_R_E_T_KEY]
        algo = config[DEFAULT][ALGORITHM] 
        payload = jwt.decode(token, secret_key, algorithms=[algo])

        check_if_token_expired(payload)

        authenticated_user = payload.get('sub')

        check_if_user_valid(authenticated_user)

    except HTTPException as e:
        # If any of our custom validation functions raise an HTTPException,
        # we re-raise it so FastAPI can catch and handle it properly.
        raise e
    except JWTError:
        # This specific exception from 'jose' library means decoding failed
        # due to signature invalidity, malformed token, etc.
        raise HTTPException(
            status_code=401, # Use 401 Unauthorized for token issues
            detail={"error_code": 401, "description": ExceptionList.TOKEN_DECODE_FAIL_ERROR}
        )
    except Exception as ex:
        # Catch any other unexpected errors and return a generic 500
        # It's better to catch specific exceptions where possible.
        print(f"An unexpected error occurred during token verification: {ex}")
        raise HTTPException(
            status_code=500,
            detail={"error_code": 500, "description": "An unexpected server error occurred during authentication."}
        )



def check_if_token_valid(authorization):
    if authorization is None or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=500,
                            detail={"error_code": 500,
                                    "description": ExceptionList.TOKEN_INVALID_ERROR})


def check_if_token_expired(payload):
    if "exp" in payload and datetime.now(timezone.utc) > datetime.fromtimestamp(payload["exp"], timezone.utc):
        raise HTTPException(status_code=500,
                            detail={"error_code": 500,
                                    "description": ExceptionList.TOKEN_EXPIRED_ERROR})

def check_if_user_valid(authenticated_user):
    if authenticated_user != AUTHENTICATED_USER:
        print("inside authentication error ...")
        raise HTTPException(status_code=401,
                            detail={"error_code": 401,
                                    "description": ExceptionList.INVALID_USER_ERROR})




