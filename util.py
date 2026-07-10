import hashlib
import tempfile
import os
import json
import time

from paddleocr import PaddleOCR

def get_file_hash(file_path: str):
    with open(file_path, 'rb') as file:
        digest = hashlib.sha256(file.read()).hexdigest()
    return digest

def get_file_as_blob(file_path: str):
    with open(file_path, 'rb') as file:
        blob_data = file.read()
    return blob_data

def get_elapsed_time_seconds(start_time_ns):
    end_time_ns = time.time_ns()
    return (end_time_ns - start_time_ns) // 1_000_000_000