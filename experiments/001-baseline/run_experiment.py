import asyncio
import json

from pathlib import Path

import httpx

from benchmark import benchmark

WORKLOAD_MATRIX_PATH = Path(__file__).parent / "workload-matrix.json"
URL = "http://127.0.0.1:8000/v1/chat/completions"

def load_workloads():
    with open(WORKLOAD_MATRIX_PATH, "r") as file:
        matrix = json.load(file)

    return matrix["workloads"]

if __name__ == "__main__":
    workloads = load_workloads()

    for workload in workloads:
        print(workload)