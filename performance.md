# Model Performance Metrics
GPU: Geforce GTX 1660ti (Notebook) - 6144MiB VRAM

## Speech Models
| Model | VRAM Usage | % of Available VRAM |
|-------|------------|---------------------|
| Canary Flash (180M) | 1.0 GB | 16.7% |
| Canary Flash (1B) | 3.6 GB | 60.0% |
| Kokoro TTS | 730 MB | 12.2% |

## Language Models
| Model | VRAM Usage | % of Available VRAM | Configuration |
|-------|------------|---------------------|---------------|
| Gemma 3 (12B) | 5.0 GB | 83.3% | Default |
| Phi-3 | 2.9 GB | 48.3% | n_ctx=512, n_threads=16, n_gpu_layers=16 |

-----------------------------
Total Current System: 4,724 MiB (4.6 GB)