# JARVIS – Just A Rather Very Intelligent System
"JARVIS: Smarter. Faster. Always Listening."

Alright, look. This is **J.A.R.V.I.S.**, your AI assistant—built smarter than whatever half-baked tech you're used to. It runs mainly on Python, obviously, and it's engineered to actually make your life easier.

---

##  Under the Hood

### Voice Recognition

J.A.R.V.I.S. actually listens to you (unlike most people):
- **Wake Word Detection**: Uses [OpenWakeWord](https://github.com/dscripka/openWakeWord), because it’s fast, very lightweight and doesn’t waste your time.
- **Speech-to-Text (STT)**: [Canary](https://huggingface.co/nvidia/canary-1b-flash) gives very fast near-perfect transcription accuracy.

### Powerhouse Intelligence

[llama.cpp](https://github.com/ggml-org/llama.cpp)—it's fast, it’s local, it’s powerful. Exactly what an LLM inference engine should be. Privacy is a given; if you don’t care about privacy, that's your problem.

### Text-to-Speech (TTS) That Doesn't Suck

[Kokoro TTS](https://github.com/hexgrad/kokoro)—efficient, clear, and disturbingly human. You’ll actually enjoy listening to this thing.
---

## Features (That Actually Matter)

- **Voice Commands**: Speak clearly, or don’t. It’ll probably figure it out anyway. Thanks to the wide-range of available ASR models you can choose from.
- **Customizable Commands**: Use the Doctrine Manager to customize input commands your way—if you're into that.
- **Local RAG Database**: Stores your stuff securely and instantly accessible. No cloud nonsense.
- **Privacy Mode**: Everything stays local. Your business stays yours.

> ⚠️ **Disclaimer**: Powerful tech equals responsibility. Sandbox or VM is recommended. Ignore this if you think you're invincible, but don't say you were not warned.

---

## 🛠 Tech Stack (The Essentials)

### Core
- **[Canary-1b-flash](https://huggingface.co/nvidia/canary-1b-flash)**: Accurate and fast voice recognition.
- **[Llama.cpp](https://github.com/ggml-org/llama.cpp)**: Local, blazing-fast LLM inference.
- **[Kokoro TTS](https://github.com/hexgrad/kokoro)**: Human-like speech without the overhead.

### Supporting Tools
- **[Nvidia NeMo](https://github.com/NVIDIA/NeMo)**
- **[ONNX](https://github.com/onnx/onnx)**
- **[PyTorch](https://github.com/pytorch/pytorch)**
- **[NumPy](https://github.com/numpy/numpy)**

---

## Installation (You Can Handle This)

### Step 1: Clone it
```bash
git clone git@github.com:molattam1/J.A.R.V.I.S..git
cd J.A.R.V.I.S.
```

### Step 2: Virtual Environment
```bash
python -m venv ./env
source env/bin/activate
```

### Step 3: Dependencies
- **Linux**
```bash
# Debian/Ubuntu
sudo apt update && sudo apt install portaudio19-dev

# Fedora
sudo dnf install portaudio-devel

# Arch/Manjaro
sudo pacman -S portaudio
```

- **macOS**
```bash
brew install portaudio
```

- **Windows**
```bash
# Chocolatey
choco install portaudio

# vcpkg
vcpkg install portaudio
```

Install Python dependencies:
```bash
pip install -r requirements.txt
```
Install final dependencies:
```bash
python pre_first_run.py
```
---
```

---

## Contribute

Think you can improve this? Good—fork it, fix it, submit it. Got something important to say? Email me at [molattamtheprogrammer@gmail.com](mailto:molattamtheprogrammer@gmail.com).

---

## Community & Support
- Join our **Discord**: [J.A.R.V.I.S. Community](https://discord.gg/yourinvite)
- Follow us on **Twitter**: [@J.A.R.V.I.S._forreal](https://twitter.com/AERO_drones)
- Check our **Forum**: [J.A.R.V.I.S. Discussions](https://github.com/yourusername/AERO/discussions)

## License

MIT License—open-source, so you can do something useful with your free time. Check [LICENSE](LICENSE) for details.

---

_Created by Omar Molattam—Deal with it._ 🚀

