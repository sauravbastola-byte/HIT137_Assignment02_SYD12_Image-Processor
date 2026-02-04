import os
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from PIL import Image, ImageTk

# =========================
# Class 1 (Member 1): ImageProcessor
# =========================
class ImageProcessor:
    """Pure OpenCV processing functions (input BGR image -> output BGR image)."""

    @staticmethod
    def to_grayscale(bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def gaussian_blur(bgr: np.ndarray, intensity: int) -> np.ndarray:
        # intensity slider 0..20 -> kernel size must be odd >= 1
        k = max(1, intensity * 2 + 1)
        return cv2.GaussianBlur(bgr, (k, k), 0)

    @staticmethod
    def canny_edges(bgr: np.ndarray, low: int = 80, high: int = 160) -> np.ndarray:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, low, high)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def adjust_brightness_contrast(bgr: np.ndarray, brightness: int, contrast: int) -> np.ndarray:
        """
        brightness: -100..100
        contrast:   -100..100
        """
        beta = brightness  # brightness shift
        # Convert contrast [-100..100] to alpha multiplier ~ [0.5..1.5]
        alpha = 1.0 + (contrast / 100.0) * 0.5
        out = cv2.convertScaleAbs(bgr, alpha=alpha, beta=beta)
        return out

    @staticmethod
    def rotate(bgr: np.ndarray, angle: int) -> np.ndarray:
        if angle == 90:
            return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
        if angle == 180:
            return cv2.rotate(bgr, cv2.ROTATE_180)
        if angle == 270:
            return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
        raise ValueError("Angle must be 90, 180, or 270")

    @staticmethod
    def flip(bgr: np.ndarray, mode: str) -> np.ndarray:
        if mode == "horizontal":
            return cv2.flip(bgr, 1)
        if mode == "vertical":
            return cv2.flip(bgr, 0)
        raise ValueError("Mode must be 'horizontal' or 'vertical'")

    @staticmethod
    def resize_scale(bgr: np.ndarray, scale: float) -> np.ndarray:
        if scale <= 0:
            raise ValueError("Scale must be > 0")
        h, w = bgr.shape[:2]
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        return cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


# =========================
# Class 2 (Member 2): HistoryManager
# =========================
class HistoryManager:
    """Manages undo/redo stacks for images."""
    def __init__(self):
        self.undo_stack: list[np.ndarray] = []
        self.redo_stack: list[np.ndarray] = []

    def push_state(self, image_bgr: np.ndarray) -> None:
        # Save a copy for undo
        self.undo_stack.append(image_bgr.copy())
        # Clear redo whenever new operation happens
        self.redo_stack.clear()

    def can_undo(self) -> bool:
        return len(self.undo_stack) > 0

    def can_redo(self) -> bool:
        return len(self.redo_stack) > 0

    def undo(self, current_bgr: np.ndarray) -> np.ndarray:
        if not self.can_undo():
            raise RuntimeError("Nothing to undo")
        self.redo_stack.append(current_bgr.copy())
        return self.undo_stack.pop()

    def redo(self, current_bgr: np.ndarray) -> np.ndarray:
        if not self.can_redo():
            raise RuntimeError("Nothing to redo")
        self.undo_stack.append(current_bgr.copy())
        return self.redo_stack.pop()


# =========================
# Class 3 (Member 3): ImageModel
# =========================
class ImageModel:
    """
    Holds current image state, file path, and connects processor + history.
    """
    SUPPORTED_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

    def __init__(self):
        self.file_path: str | None = None
        self.image_bgr: np.ndarray | None = None
        self.processor = ImageProcessor()
        self.history = HistoryManager()

    def has_image(self) -> bool:
        return self.image_bgr is not None

    def load(self, path: str) -> None:
        ext = os.path.splitext(path.lower())[1]
        if ext not in self.SUPPORTED_EXTS:
            raise ValueError("Unsupported file type. Use JPG/PNG/BMP.")
        img = cv2.imread(path)
        if img is None:
            raise ValueError("Could not read image file.")
        self.file_path = path
        self.image_bgr = img
        # Reset history on new load
        self.history = HistoryManager()

    def save(self, path: str | None = None) -> None:
        if not self.has_image():
            raise RuntimeError("No image to save.")
        save_path = path or self.file_path
        if not save_path:
            raise RuntimeError("No save path. Use Save As.")
        ext = os.path.splitext(save_path.lower())[1]
        if ext not in self.SUPPORTED_EXTS:
            raise ValueError("Unsupported save format. Use JPG/PNG/BMP.")
        ok = cv2.imwrite(save_path, self.image_bgr)
        if not ok:
            raise RuntimeError("Failed to save image.")
        self.file_path = save_path

    def apply(self, operation_fn) -> None:
        """Apply a processing function that returns a new image."""
        if not self.has_image():
            raise RuntimeError("No image loaded.")
        # Record current state for undo
        self.history.push_state(self.image_bgr)
        # Apply operation
        self.image_bgr = operation_fn(self.image_bgr)

    def undo(self) -> None:
        if not self.has_image():
            raise RuntimeError("No image loaded.")
        self.image_bgr = self.history.undo(self.image_bgr)

    def redo(self) -> None:
        if not self.has_image():
            raise RuntimeError("No image loaded.")
        self.image_bgr = self.history.redo(self.image_bgr)

    def get_status_text(self) -> str:
        if not self.has_image():
            return "No image loaded"
        h, w = self.image_bgr.shape[:2]
        name = os.path.basename(self.file_path) if self.file_path else "Unsaved"
        return f"{name} | {w}x{h}px"


# =========================
# Class 4 (Member 4): ImageEditorGUI
# =========================

class ImageEditorGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("HIT137 Assignment 3 - Image Editor (Tkinter + OpenCV)")
        self.root.geometry("1100x700")
        self.root.minsize(900, 600)

        self.model = ImageModel()

        # Slider preview base (same logic as your previous version)
        self._slider_preview_base = None

        # --- Theme colors (blue + white) ---
        self.COLOR_BG = "#F6F8FB"        # app background
        self.COLOR_SIDEBAR = "#0B3D91"   # deep blue
        self.COLOR_SIDEBAR_2 = "#0E4DB7" # lighter blue highlight
        self.COLOR_WHITE = "#FFFFFF"
        self.COLOR_TEXT = "#0F172A"      # dark text
        self.COLOR_MUTED = "#64748B"     # grey text
        self.COLOR_BORDER = "#DDE3EA"

        self._apply_modern_theme()
        self._build_menu()
        self._build_layout()
        self._update_ui_state()
        self.refresh_image_view()

        self.root.bind("<Configure>", lambda e: self.refresh_image_view())

    # ---------- THEME ----------
    def _apply_modern_theme(self):
        self.root.configure(bg=self.COLOR_BG)

        # If sv-ttk is installed, use it (best modern look)
        try:
            import sv_ttk
            sv_ttk.set_theme("light")
        except Exception:
            pass

        self.style = ttk.Style(self.root)
        # Some systems need a theme selected first:
        try:
            self.style.theme_use("clam")
        except Exception:
            pass

        # Base styling
        self.style.configure("TFrame", background=self.COLOR_BG)
        self.style.configure("Card.TFrame", background=self.COLOR_WHITE, relief="flat")
        self.style.configure("Sidebar.TFrame", background=self.COLOR_SIDEBAR)

        self.style.configure("TLabel", background=self.COLOR_BG, foreground=self.COLOR_TEXT, font=("Helvetica", 12))
        self.style.configure("Title.TLabel", background=self.COLOR_SIDEBAR, foreground="white", font=("Helvetica", 16, "bold"))
        self.style.configure("SidebarLabel.TLabel", background=self.COLOR_SIDEBAR, foreground="white", font=("Helvetica", 11))

        self.style.configure(
            "Primary.TButton",
            font=("Helvetica", 11, "bold"),
            padding=10
        )
        self.style.map(
            "Primary.TButton",
            foreground=[("disabled", "#94A3B8")],
        )

        self.style.configure(
            "TButton",
            font=("Helvetica", 11),
            padding=8
        )

        self.style.configure("TScale", background=self.COLOR_WHITE)

    # ---------- MENU ----------
    def _build_menu(self):
        menubar = tk.Menu(self.root)

        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Open", command=self.open_image)
        file_menu.add_command(label="Save", command=self.save_image)
        file_menu.add_command(label="Save As", command=self.save_image_as)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.exit_app)

        edit_menu = tk.Menu(menubar, tearoff=0)
        edit_menu.add_command(label="Undo", command=self.undo_action)
        edit_menu.add_command(label="Redo", command=self.redo_action)

        menubar.add_cascade(label="File", menu=file_menu)
        menubar.add_cascade(label="Edit", menu=edit_menu)
        self.root.config(menu=menubar)

    # ---------- LAYOUT ----------
    def _build_layout(self):
        # Root container
        self.main = ttk.Frame(self.root, style="TFrame")
        self.main.pack(fill=tk.BOTH, expand=True)

        # Sidebar (blue)
        self.sidebar = ttk.Frame(self.main, style="Sidebar.TFrame", width=300)
        self.sidebar.pack(side=tk.LEFT, fill=tk.Y)
        self.sidebar.pack_propagate(False)

        # Workspace (white "card")
        self.workspace_outer = ttk.Frame(self.main, style="TFrame", padding=14)
        self.workspace_outer.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.workspace = ttk.Frame(self.workspace_outer, style="Card.TFrame", padding=14)
        self.workspace.pack(fill=tk.BOTH, expand=True)

        # ---- Sidebar content ----
        header = ttk.Label(self.sidebar, text="Controls", style="Title.TLabel")
        header.pack(fill=tk.X, padx=10, pady=(10, 12))

        # Quick buttons
        self.btn_gray = ttk.Button(self.sidebar, text="Grayscale", command=self.apply_grayscale)
        self.btn_edges = ttk.Button(self.sidebar, text="Canny Edges", command=self.apply_edges)
        self.btn_gray.pack(fill=tk.X, padx=12, pady=6)
        self.btn_edges.pack(fill=tk.X, padx=12, pady=6)

        # Rotate group
        rot_frame = ttk.LabelFrame(self.sidebar, text="Rotate", padding=10)
        rot_frame.pack(fill=tk.X, padx=12, pady=10)
        self.btn_r90 = ttk.Button(rot_frame, text="90°", command=lambda: self.apply_rotate(90))
        self.btn_r180 = ttk.Button(rot_frame, text="180°", command=lambda: self.apply_rotate(180))
        self.btn_r270 = ttk.Button(rot_frame, text="270°", command=lambda: self.apply_rotate(270))
        for b in (self.btn_r90, self.btn_r180, self.btn_r270):
            b.pack(fill=tk.X, pady=4)

        # Flip group
        flip_frame = ttk.LabelFrame(self.sidebar, text="Flip", padding=10)
        flip_frame.pack(fill=tk.X, padx=12, pady=10)
        self.btn_fh = ttk.Button(flip_frame, text="Horizontal", command=lambda: self.apply_flip("horizontal"))
        self.btn_fv = ttk.Button(flip_frame, text="Vertical", command=lambda: self.apply_flip("vertical"))
        self.btn_fh.pack(fill=tk.X, pady=4)
        self.btn_fv.pack(fill=tk.X, pady=4)

        # Resize
        resize_frame = ttk.LabelFrame(self.sidebar, text="Resize / Scale", padding=10)
        resize_frame.pack(fill=tk.X, padx=12, pady=10)
        self.btn_scale = ttk.Button(resize_frame, text="Scale…", command=self.apply_resize_dialog)
        self.btn_scale.pack(fill=tk.X, pady=4)

        # Sliders
        adj_frame = ttk.LabelFrame(self.sidebar, text="Adjustments", padding=10)
        adj_frame.pack(fill=tk.X, padx=12, pady=10)

        self.blur_var = tk.IntVar(value=0)
        self.bright_var = tk.IntVar(value=0)
        self.contrast_var = tk.IntVar(value=0)

        ttk.Label(adj_frame, text="Blur (0–20)").pack(anchor="w")
        self.blur_slider = ttk.Scale(adj_frame, from_=0, to=20, orient="horizontal",
                                     command=lambda v: self._preview_slider_change())
        self.blur_slider.pack(fill=tk.X, pady=(4, 10))

        ttk.Label(adj_frame, text="Brightness (-100–100)").pack(anchor="w")
        self.bright_slider = ttk.Scale(adj_frame, from_=-100, to=100, orient="horizontal",
                                       command=lambda v: self._preview_slider_change())
        self.bright_slider.pack(fill=tk.X, pady=(4, 10))

        ttk.Label(adj_frame, text="Contrast (-100–100)").pack(anchor="w")
        self.contrast_slider = ttk.Scale(adj_frame, from_=-100, to=100, orient="horizontal",
                                         command=lambda v: self._preview_slider_change())
        self.contrast_slider.pack(fill=tk.X, pady=(4, 10))

        # Apply + reset sliders
        self.btn_commit_sliders = ttk.Button(adj_frame, text="Apply Slider Changes", command=self.commit_slider_changes)
        self.btn_reset_sliders = ttk.Button(adj_frame, text="Reset Sliders", command=lambda: self.reset_sliders(reset_image_base=True))
        self.btn_commit_sliders.pack(fill=tk.X, pady=(6, 4))
        self.btn_reset_sliders.pack(fill=tk.X, pady=(0, 4))

        # Undo/Redo
        hist_frame = ttk.LabelFrame(self.sidebar, text="History", padding=10)
        hist_frame.pack(fill=tk.X, padx=12, pady=10)
        self.btn_undo = ttk.Button(hist_frame, text="Undo", command=self.undo_action)
        self.btn_redo = ttk.Button(hist_frame, text="Redo", command=self.redo_action)
        self.btn_undo.pack(fill=tk.X, pady=4)
        self.btn_redo.pack(fill=tk.X, pady=4)

        # ---- Workspace content ----
        self.image_area = tk.Label(self.workspace, bg=self.COLOR_WHITE)
        self.image_area.pack(fill=tk.BOTH, expand=True)

        # Overlay “Open image” when no image loaded
        self.overlay = ttk.Frame(self.workspace, style="Card.TFrame")
        self.overlay.place(relx=0.5, rely=0.5, anchor="center")

        ttk.Label(self.overlay, text="Open an image to start", font=("Helvetica", 16, "bold"),
                  background=self.COLOR_WHITE, foreground=self.COLOR_TEXT).pack(pady=(0, 10))

        self.btn_open_big = ttk.Button(self.overlay, text="Open Image", style="Primary.TButton", command=self.open_image)
        self.btn_open_big.pack()

        # Status bar
        self.status_var = tk.StringVar(value="No image loaded")
        self.status = ttk.Label(self.root, textvariable=self.status_var, anchor="w", padding=8)
        self.status.pack(side=tk.BOTTOM, fill=tk.X)

    # ---------- UI STATE ----------
    def _update_ui_state(self):
        has_img = self.model.has_image()
        state = tk.NORMAL if has_img else tk.DISABLED

        # enable/disable controls
        for w in [
            self.btn_gray, self.btn_edges, self.btn_r90, self.btn_r180, self.btn_r270,
            self.btn_fh, self.btn_fv, self.btn_scale,
            self.btn_commit_sliders, self.btn_reset_sliders,
            self.btn_undo, self.btn_redo
        ]:
            w.configure(state=state)

        for s in [self.blur_slider, self.bright_slider, self.contrast_slider]:
            s.configure(state=state)

        # show/hide overlay
        if has_img:
            self.overlay.place_forget()
        else:
            self.overlay.place(relx=0.5, rely=0.5, anchor="center")

        self.status_var.set(self.model.get_status_text())

    # ---------- IMAGE DISPLAY ----------
    def _bgr_to_tk_image(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)

        w = max(1, self.image_area.winfo_width())
        h = max(1, self.image_area.winfo_height())

        iw, ih = pil.size
        scale = min(w / iw, h / ih)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        pil = pil.resize((nw, nh), Image.Resampling.LANCZOS)

        return ImageTk.PhotoImage(pil)

    def refresh_image_view(self):
        if not self.model.has_image():
            self.image_area.configure(image="", text="")
            self._update_ui_state()
            return

        tk_img = self._bgr_to_tk_image(self.model.image_bgr)
        self.image_area.configure(image=tk_img)
        self.image_area.image = tk_img
        self._update_ui_state()

    def safe_action(self, fn):
        try:
            fn()
        except Exception as e:
            messagebox.showerror("Error", str(e))
        finally:
            self.refresh_image_view()

    # ---------- FILE ACTIONS ----------
    def open_image(self):
        def _do():
            path = filedialog.askopenfilename(
                title="Open Image",
                filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")]
            )
            if not path:
                return
            self.model.load(path)
            self.reset_sliders(reset_image_base=True)

        self.safe_action(_do)

    def save_image(self):
        def _do():
            if not self.model.has_image():
                raise RuntimeError("No image loaded.")
            if not self.model.file_path:
                self.save_image_as()
                return
            self.model.save()
            messagebox.showinfo("Saved", "Image saved successfully.")
        self.safe_action(_do)

    def save_image_as(self):
        def _do():
            if not self.model.has_image():
                raise RuntimeError("No image loaded.")
            path = filedialog.asksaveasfilename(
                title="Save Image As",
                defaultextension=".png",
                filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg *.jpeg"), ("BMP", "*.bmp")]
            )
            if not path:
                return
            self.model.save(path)
            messagebox.showinfo("Saved", "Image saved successfully.")
        self.safe_action(_do)

    def exit_app(self):
        if messagebox.askyesno("Exit", "Are you sure you want to exit?"):
            self.root.destroy()

    # ---------- EDIT ACTIONS ----------
    def undo_action(self):
        self.safe_action(lambda: self.model.undo())

    def redo_action(self):
        self.safe_action(lambda: self.model.redo())

    # ---------- BUTTON OPERATIONS ----------
    def apply_grayscale(self):
        self.safe_action(lambda: self.model.apply(self.model.processor.to_grayscale))

    def apply_edges(self):
        self.safe_action(lambda: self.model.apply(self.model.processor.canny_edges))

    def apply_rotate(self, angle: int):
        self.safe_action(lambda: self.model.apply(lambda img: self.model.processor.rotate(img, angle)))

    def apply_flip(self, mode: str):
        self.safe_action(lambda: self.model.apply(lambda img: self.model.processor.flip(img, mode)))

    def apply_resize_dialog(self):
        def _do():
            scale = simpledialog.askfloat("Scale", "Enter scale factor (e.g., 0.5, 1.0, 2.0):", minvalue=0.1, maxvalue=10.0)
            if scale is None:
                return
            self.model.apply(lambda img: self.model.processor.resize_scale(img, float(scale)))
        self.safe_action(_do)

    # ---------- SLIDER PREVIEW + COMMIT ----------
    def _preview_slider_change(self):
        if not self.model.has_image():
            return

        if self._slider_preview_base is None:
            self._slider_preview_base = self.model.image_bgr.copy()

        base = self._slider_preview_base.copy()

        blur_val = int(float(self.blur_slider.get()))
        b = int(float(self.bright_slider.get()))
        c = int(float(self.contrast_slider.get()))

        preview = base
        if blur_val > 0:
            preview = self.model.processor.gaussian_blur(preview, blur_val)
        if b != 0 or c != 0:
            preview = self.model.processor.adjust_brightness_contrast(preview, b, c)

        tk_img = self._bgr_to_tk_image(preview)
        self.image_area.configure(image=tk_img)
        self.image_area.image = tk_img
        self.status_var.set(self.model.get_status_text() + " | Preview (not applied)")

    def commit_slider_changes(self):
        def _do():
            if not self.model.has_image():
                raise RuntimeError("No image loaded.")
            if self._slider_preview_base is None:
                return

            base = self._slider_preview_base.copy()
            blur_val = int(float(self.blur_slider.get()))
            b = int(float(self.bright_slider.get()))
            c = int(float(self.contrast_slider.get()))

            def op(_ignored):
                out = base
                if blur_val > 0:
                    out = self.model.processor.gaussian_blur(out, blur_val)
                if b != 0 or c != 0:
                    out = self.model.processor.adjust_brightness_contrast(out, b, c)
                return out

            self.model.apply(op)
            self._slider_preview_base = None

        self.safe_action(_do)

    def reset_sliders(self, reset_image_base: bool = False):
        self.blur_slider.set(0)
        self.bright_slider.set(0)
        self.contrast_slider.set(0)
        if reset_image_base:
            self._slider_preview_base = None
        self.refresh_image_view()



def main():
    root = tk.Tk()
    app = ImageEditorGUI(root)

    # Refresh view when window is resized
    def on_resize(event):
        app.refresh_image_view()

    root.bind("<Configure>", on_resize)
    root.mainloop()


if __name__ == "__main__":
    main()
