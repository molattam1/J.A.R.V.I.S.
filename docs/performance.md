# Performance

## Corpus ingestion

A local benchmark compared the previous per-chunk writer with the current batched writer. It inserted 1,000 passages and precomputed 768-dimensional embeddings into fresh databases, with three repetitions on Apple Silicon under Python 3.13. Timings cover Python serialization and SQLite writes, with model inference and filesystem setup excluded.

| Write path | Median time |
| --- | ---: |
| Previous connection, JSON serialization, and commit for each chunk | 1.093 s |
| Transaction per document with binary float32 vectors | 0.074 s |

The batched path took about one fifteenth of the previous write time in this test. It also replaces a document atomically, so a failed re-ingestion leaves the previous version available. The Python pipeline delegates vector search to sqlite-vec, local chat inference to llama.cpp, and optional speech inference to runtime libraries such as CTranslate2 and ONNX Runtime.

## Model memory

Previous development observations on an RTX 5070 Ti with 16 GB of VRAM put Qwen2.5-32B-Instruct Q4_K_M near 13 GB and Canary Flash 180M near 1 GB. These are historical observations. Actual memory use depends on the model, quantization, context length, and runtime.
