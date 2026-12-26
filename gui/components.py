import tkinter as tk
from typing import Callable


def build_header_bar(
    parent: tk.Misc,
    title: str,
    on_minimize: Callable[[], None],
    on_toggle_maximize: Callable[[], None],
    on_close: Callable[[], None],
) -> tuple[tk.Frame, tk.Button]:
    """
    Create the top header bar with title and mouse/touch-friendly
    Minimize, Maximize/Restore, and Close buttons.
    Returns (header_frame, maximize_button).
    """
    header = tk.Frame(parent, bg="#0B1219", height=48)
    header.pack(fill="x", side="top")
    header.pack_propagate(False)

    title_label = tk.Label(
        header,
        text=title,
        font=("Arial", 16, "bold"),
        bg="#0B1219",
        fg="white",
        padx=14,
    )
    title_label.pack(side="left", fill="y")

    controls = tk.Frame(header, bg="#0B1219")
    controls.pack(side="right", fill="y", padx=6)

    btn_style = {
        "font": ("Arial", 13, "bold"),
        "bd": 0,
        "relief": "flat",
        "width": 4,
        "cursor": "hand2",
        "fg": "white",
    }

    min_btn = tk.Button(
        controls,
        text="—",
        bg="#1E293B",
        activebackground="#334155",
        activeforeground="white",
        command=on_minimize,
        **btn_style,
    )
    min_btn.pack(side="left", padx=3, pady=6, fill="y")

    max_btn = tk.Button(
        controls,
        text="□",
        bg="#1E293B",
        activebackground="#334155",
        activeforeground="white",
        command=on_toggle_maximize,
        **btn_style,
    )
    max_btn.pack(side="left", padx=3, pady=6, fill="y")

    close_btn = tk.Button(
        controls,
        text="✕",
        bg="#DC2626",
        activebackground="#B91C1C",
        activeforeground="white",
        command=on_close,
        **btn_style,
    )
    close_btn.pack(side="left", padx=(3, 4), pady=6, fill="y")

    return header, max_btn
