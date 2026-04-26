# Model Performance Metrics

## Current Hardware
**GPU:** RTX 5070 Ti — 16 GB VRAM
**CPU:** Ryzen 9 9950X — 16 cores / 32 threads

## Language Models
| Model | VRAM Usage | % of Available VRAM | Configuration |
|-------|------------|---------------------|---------------|
| Qwen2.5-32B-Instruct Q4_K_M | ~13 GB | ~81% | target inference server |

## Voice Pipeline (v3 — future)
| Model | VRAM Usage | % of Available VRAM |
|-------|------------|---------------------|
| Canary Flash (180M) | 1.0 GB | 6.3% |
| Canary Flash (1B) | 3.6 GB | 22.5% |
| Kokoro TTS (82M) | 730 MB | 4.6% |

---

## Legacy Reference (GTX 1660 Ti — 6 GB)
| Model | VRAM Usage | Configuration |
|-------|------------|---------------|
| Gemma 3 (12B) | 5.0 GB | Default |
| Phi-3 | 2.9 GB | n_ctx=512, n_threads=16, n_gpu_layers=16 |
| Canary Flash (180M) | 1.0 GB | — |
| Kokoro TTS | 730 MB | — |
