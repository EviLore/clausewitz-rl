"""Image preparation for the two-choice left/right localization probe."""

from PIL import Image


def separate_halves(board: Image.Image, gap: int) -> Image.Image:
    """Move the two halves apart without resampling, inspecting markers or using state."""
    if board.mode != "RGB" or board.width % 2 or gap <= 0:
        raise ValueError("Expected an even-width RGB board and a positive gutter")
    mid = board.width // 2
    canvas = Image.new("RGB", (board.width + gap, board.height), "#8291a2")
    canvas.paste(board.crop((0, 0, mid, board.height)), (0, 0))
    canvas.paste(board.crop((mid, 0, board.width, board.height)), (mid + gap, 0))
    return canvas
