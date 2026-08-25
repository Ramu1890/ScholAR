import requests
import pickle
from concurrent.futures import ThreadPoolExecutor, as_completed
URL = "http://localhost:12351/retrieve"
collections = [
    "openresearcher_computer_science_2401",
    "openresearcher_quantitative_finance_2401",
    "openresearcher_statistics_2401",
]
def retrieve(collection_name):
    payload = {
        "query": "large language models",
        "collection_name": collection_name,
    }
    print(f"START: {collection_name}", flush=True)
    response = requests.post(
        URL,
        json=payload,
        timeout=120,
    )
    print(
        f"RESPONSE: {collection_name} "
        f"STATUS={response.status_code} "
        f"BYTES={len(response.content)}",
        flush=True,
    )
    response.raise_for_status()
    nodes = pickle.loads(response.content)
    return collection_name, len(nodes)
print("=" * 60, flush=True)
print("QDRANT MULTI-COLLECTION TEST", flush=True)
print("=" * 60, flush=True)
with ThreadPoolExecutor(max_workers=3) as executor:
    futures = [
        executor.submit(retrieve, collection)
        for collection in collections
    ]
    for future in as_completed(futures):
        try:
            collection, count = future.result()
            print(
                f"SUCCESS: {collection} -> {count} nodes",
                flush=True,
            )
        except Exception as e:
            print(
                f"ERROR: {repr(e)}",
                flush=True,
            )
print("=" * 60, flush=True)
print("TEST COMPLETE", flush=True)
print("=" * 60, flush=True)
