# ARDEN AI Studio

A Windows desktop prototype for turning short scripts into narrated videos with subtitles. Designed for experimenting with Kyrgyz, Russian and English narration on personal hardware.

## Quick start with recorded speech

Use Python 3.11 (64-bit) with Tkinter. From PowerShell in the project directory run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
mkdir voice
```

Place one recording per scene in the voice folder, starting with `01.wav`, then `02.wav`. Launch the editor:

```powershell
.\.venv\Scripts\python.exe studio.py
```

Choose the WAV option and the CPU renderer. Enter one line per scene, with a vertical bar separating the spoken text from the optional visual prompt:

```text
Салам, Бишкек! | Sunrise over snowy mountains
```

The CPU renderer generates procedural animation. Visual prompts are for experimental GPU backends. Find ARDEN.mp4 and captions.srt inside the timestamped output folder.

## Optional features

Speech synthesis requires PyTorch and compatible MMS voice weights. GPU video backends require CUDA, PyTorch, Diffusers and model-specific dependencies. These features may require substantial downloads and have not been verified for this release. Check each model's license and access requirements before use.

No recordings, model weights or generated videos are included.
