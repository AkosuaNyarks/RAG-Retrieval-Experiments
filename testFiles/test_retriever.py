import torch
import faiss
from flashrag.config import Config
from flashrag.utils import get_retriever


config_dict = {
    "data_dir": "dataset/",
    "index_path": "examples/quick_start/indexes/e5_Flat.index",
    "corpus_path": "examples/quick_start/indexes/general_knowledge.jsonl",
    "model2path": {"e5":"/Users/akosuaaidoo/projects/Research/models/e5-base-v2"},
    "retrieval_method": "e5",
    "metrics": ["em", "f1", "acc"],
    "retrieval_topk": 1,
    "save_intermediate_data": True,
}
print("Creating config", flush=True)
config = Config(config_dict=config_dict)

print("Creating retriever", flush=True)
retriever = get_retriever(config)

print("Searching", flush=True)
query = "What causes earthquakes?"
retrieval_results = retriever.search(query)

print(retrieval_results, flush=True)