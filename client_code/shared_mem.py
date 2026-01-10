from multiprocessing import shared_memory
import pickle


def create_shared_memory(session_obj, session_id):
    serialized = pickle.dumps(session_obj)
    size = len(serialized)
    shm = shared_memory.SharedMemory(create=True, size=size, name = session_id)
    shm.buf[:size] = serialized
    shm.close()
    return shm


def close_and_unlink_shared_memory(shm_name):
    try:
        shm = shared_memory.SharedMemory(name=shm_name, create=False)
        shm.close()
        shm.unlink()
        print(f"Successfully unlinked shared memory: {shm_name}")
    except FileNotFoundError:
        print(f"Shared memory {shm_name} not found.")
    except Exception as e:
        print(f"Error closing shared memory {shm_name}: {e}")