"""FinSight RAG package."""
import os

# faiss-cpu and PyTorch each bundle their own OpenMP runtime on macOS. Two runtimes
# running multi-threaded in one process can segfault (it happens when faiss is imported
# before torch). Limiting OpenMP to one thread avoids it; our workload is small.
# It must run before faiss or torch is imported, so it lives in the package's __init__:
# every `from finsight... import ...` runs this file first.
os.environ.setdefault("OMP_NUM_THREADS", "1")