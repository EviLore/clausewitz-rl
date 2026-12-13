"""Image preparation for the two-choice left/right localization probe."""

import math
import tempfile
from pathlib import Path

from PIL import Image

from clausewitz.llm.choice_probe import decision


def separate_halves(board: Image.Image, gap: int) -> Image.Image:
    """Move the two halves apart without resampling, inspecting markers or using state."""
    if board.mode != "RGB" or board.width % 2 or gap <= 0:
        raise ValueError("Expected an even-width RGB board and a positive gutter")
    mid = board.width // 2
    canvas = Image.new("RGB", (board.width + gap, board.height), "#8291a2")
    canvas.paste(board.crop((0, 0, mid, board.height)), (0, 0))
    canvas.paste(board.crop((mid, 0, board.width, board.height)), (mid + gap, 0))
    return canvas


def ring_prompt(reverse):
    a, b = ("right", "left") if reverse else ("left", "right")
    return (f"Which half of the board contains the yellow ring around a blue disc?\n"
            f"A. {a} half\nB. {b} half\nReply A or B.")


def locate_ring(policy, board: Image.Image) -> str:
    """Classify the marked half of a 288×288 board with an existing Qwen ChoiceModel.

    This two-choice probe uses a 64-pixel center gutter and both answer orders.
    Use only for ring localization. Other game tasks rely on the original distances.
    """
    if board.size != (288, 288):
        raise ValueError("Expected a 288x288 ring-task board")
    separated = separate_halves(board, 64)
    net = policy.model
    was_training = net.training
    net.eval()
    try:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "board.png"
            separated.save(path)
            margins = [float(policy.margin(net, policy.inputs(ring_prompt(rev), path)).item())
                       for rev in (False, True)]
        if not all(map(math.isfinite, margins)):
            raise ValueError("Nonfinite choice logits")
        return ("left", "right")[decision(margins)]
    finally:
        net.train(was_training)
