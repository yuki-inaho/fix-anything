import torch

# PyTorch 2.16 removed torch.jit.script. The pinned DiffSynth-Studio still decorates one helper of its Kolors text
# encoder with it at import time. FixAnything never runs that model, so leaving the function as plain Python is enough.
# Import fixanything before diffsynth.
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda function: function

__version__ = "0.1.0"

from .data import load_frames, save_frames, save_video, crop_and_resize, side_by_side

__all__ = ["load_frames", "save_frames", "save_video", "crop_and_resize", "side_by_side"]
