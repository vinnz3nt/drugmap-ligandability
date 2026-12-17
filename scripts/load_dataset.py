from datasets import load_dataset
from time import perf_counter as pc
start = pc()
ds = load_dataset("ymanasa2000/DrugMap_Ligandability", "KB03")
stop = pc()
print(f"time taken: {stop - start}")
print(type(ds))
