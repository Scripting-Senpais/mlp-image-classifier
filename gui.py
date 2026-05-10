"""
============================================================
  PART 4 - FRONTEND & INFERENCE ENGINEER
  Traffic Sign Classifier — Upload & Inference Pipeline

"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
from PIL import Image, ImageTk
import os

# ── TensorFlow / Keras ─────────────────────────────────────
try:
    from tensorflow.keras.models import load_model
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

# ── Class Names ───────────────────────────────────
CLASS_NAMES = {
    0:  "Speed limit (20km/h)",       1:  "Speed limit (30km/h)",
    2:  "Speed limit (50km/h)",       3:  "Speed limit (60km/h)",
    4:  "Speed limit (70km/h)",       5:  "Speed limit (80km/h)",
    6:  "End of speed limit (80km/h)",7:  "Speed limit (100km/h)",
    8:  "Speed limit (120km/h)",      9:  "No passing",
    10: "No passing (>3.5t)",         11: "Right-of-way at intersection",
    12: "Priority road",              13: "Yield",
    14: "Stop",                       15: "No vehicles",
    16: "No vehicles (>3.5t)",        17: "Do not enter",
    18: "General caution",            19: "Dangerous curve (left)",
    20: "Dangerous curve (right)",    21: "Double curve",
    22: "Bumpy road",                 23: "Slippery road",
    24: "Road narrows (right)",       25: "Road work",
    26: "Traffic signals",            27: "Pedestrians",
    28: "Children crossing",          29: "Bicycles crossing",
    30: "Beware of ice/snow",         31: "Wild animals crossing",
    32: "End of all speed limits",    33: "Turn right ahead",
    34: "Turn left ahead",            35: "Ahead only",
    36: "Go straight or right",       37: "Go straight or left",
    38: "Keep right",                 39: "Keep left",
    40: "Roundabout mandatory",       41: "End of no passing",
    42: "End of no passing (>3.5t)",
}

IMG_SIZE     = 32
NUM_CLASSES  = 43
PREVIEW_SIZE = 320
MODEL_PATH   = "mlp_model.h5"


#  INFERENCE PIPELINE
def preprocess_pil_image(pil_img: Image.Image) -> np.ndarray:
    
    img = pil_img.convert("RGB")

    # Step 2: Center-crop to square so the sign fills the frame
    w, h     = img.size
    min_side = min(w, h)
    left     = (w - min_side) // 2
    top      = (h - min_side) // 2
    img      = img.crop((left, top, left + min_side, top + min_side))

    # Step 3: Resize to 32×32
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)

    # Step 4-5: Normalize + flatten
    arr = np.array(img, dtype="float32") / 255.0
    return arr.reshape(1, -1)


def run_inference(model, pil_img: Image.Image):
    """Returns (predicted_class, confidence %, full softmax array)."""
    arr = preprocess_pil_image(pil_img)
    if model is not None:
        probs = model.predict(arr, verbose=0)[0]
    else:
        probs = np.random.dirichlet(np.ones(NUM_CLASSES) * 0.5)
    pred_class = int(np.argmax(probs))
    confidence = float(probs[pred_class]) * 100
    return pred_class, confidence, probs


#  GUI APPLICATION

class TrafficSignApp(tk.Tk):

    P = {
        "bg":      "#0D0D0D",
        "surface": "#161616",
        "panel":   "#1E1E1E",
        "accent":  "#E8C547",
        "accent2": "#4FC3F7",
        "danger":  "#EF5350",
        "green":   "#4CAF50",
        "text":    "#F5F5F5",
        "subtext": "#9E9E9E",
        "border":  "#2C2C2C",
    }

    def __init__(self):
        super().__init__()
        self.title("Traffic Sign Classifier  |  MLP Inference Engine")
        self.configure(bg=self.P["bg"])
        self.resizable(False, False)

        self.model        = None
        self.uploaded_img = None

        self._load_model()
        self._build_ui()

    # ── Model Loading ──────────────────────────────────────
    def _load_model(self):
        if not TF_AVAILABLE:
            return
        if os.path.exists(MODEL_PATH):
            try:
                self.model = load_model(MODEL_PATH)
                print(f"[OK] Model loaded from '{MODEL_PATH}'")
            except Exception as e:
                print(f"[!] Could not load model: {e}")
        else:
            print(f"[!] '{MODEL_PATH}' not found — running in DEMO mode.")

    # ── UI ─────────────────────────────────────────────────
    def _build_ui(self):
        P = self.P

        # Header
        header = tk.Frame(self, bg=P["bg"], pady=14)
        header.pack(fill="x", padx=24)

        tk.Label(header, text="Traffic Sign Classifier",
                 font=("Georgia", 20, "bold"),
                 bg=P["bg"], fg=P["text"]).pack(side="left", padx=10)

        mode_txt = "  DEMO MODE  " if self.model is None else "  MODEL LOADED  "
        mode_col = P["danger"]      if self.model is None else P["green"]
        tk.Label(header, text=mode_txt,
                 font=("Courier New", 9, "bold"),
                 bg=mode_col, fg="white", padx=6, pady=3).pack(side="right")

        tk.Frame(self, bg=P["border"], height=1).pack(fill="x", padx=24)

        # Body
        body = tk.Frame(self, bg=P["bg"])
        body.pack(padx=24, pady=16, fill="both")

        # ── LEFT: Upload Panel ─────────────────────────────
        left = tk.Frame(body, bg=P["surface"],
                        highlightbackground=P["border"],
                        highlightthickness=1)
        left.pack(side="left", fill="both")

        tk.Label(left, text="INPUT IMAGE",
                 font=("Courier New", 10, "bold"),
                 bg=P["panel"], fg=P["subtext"],
                 pady=10).pack(fill="x")

        self._preview_frame = tk.Frame(left, bg=P["panel"],
                                       width=PREVIEW_SIZE, height=PREVIEW_SIZE,
                                       cursor="hand2")
        self._preview_frame.pack(padx=16, pady=(8, 0))
        self._preview_frame.pack_propagate(False)
        self._preview_frame.bind("<Button-1>", lambda e: self._open_file())

        self._preview_label = tk.Label(
            self._preview_frame,
            text="Click to upload\na traffic sign image",
            font=("Courier New", 12),
            bg=P["panel"], fg=P["subtext"],
            justify="center", cursor="hand2"
        )
        self._preview_label.place(relx=0.5, rely=0.5, anchor="center")
        self._preview_label.bind("<Button-1>", lambda e: self._open_file())

        # Filename
        self._filename_var = tk.StringVar(value="No file selected")
        tk.Label(left, textvariable=self._filename_var,
                 font=("Courier New", 8), bg=P["surface"],
                 fg=P["subtext"], pady=4).pack()

        # Buttons
        btn_row = tk.Frame(left, bg=P["surface"])
        btn_row.pack(fill="x", padx=16, pady=(4, 14))

        self._btn(btn_row, "Browse Image", self._open_file,
                  P["panel"]).pack(side="left", padx=(0, 8))
        self._btn(btn_row, "Classify", self._classify,
                  P["accent"], fg="#000000").pack(side="left")
        self._btn(btn_row, "Clear", self._clear_all,
                  P["panel"]).pack(side="left", padx=(8, 0))

        # ── RIGHT: Results Panel ───────────────────────────
        right = tk.Frame(body, bg=P["panel"],
                         highlightbackground=P["border"],
                         highlightthickness=1)
        right.pack(side="left", fill="both", padx=(16, 0))
        right.pack_propagate(False)
        right.configure(width=340)

        tk.Label(right, text="PREDICTION",
                 font=("Courier New", 10, "bold"),
                 bg=P["panel"], fg=P["subtext"],
                 pady=10).pack()

        # Prediction box
        pred_box = tk.Frame(right, bg=P["surface"], pady=16)
        pred_box.pack(fill="x", padx=16)

        self.pred_icon = tk.Label(pred_box, text="?",
                                  font=("Segoe UI Emoji", 40),
                                  bg=P["surface"], fg=P["accent"])
        self.pred_icon.pack()

        self.pred_label = tk.Label(pred_box, text="—",
                                   font=("Georgia", 13, "bold"),
                                   bg=P["surface"], fg=P["text"],
                                   wraplength=290, justify="center")
        self.pred_label.pack(pady=(4, 0))

        self.pred_class = tk.Label(pred_box, text="Class  —",
                                   font=("Courier New", 10),
                                   bg=P["surface"], fg=P["subtext"])
        self.pred_class.pack()

        # Confidence bar
        tk.Frame(right, bg=P["border"], height=1).pack(fill="x", padx=16, pady=12)
        conf_row = tk.Frame(right, bg=P["panel"])
        conf_row.pack(fill="x", padx=16)
        tk.Label(conf_row, text="Confidence",
                 font=("Courier New", 9),
                 bg=P["panel"], fg=P["subtext"]).pack(anchor="w")

        self.conf_var = tk.DoubleVar(value=0)
        ttk.Progressbar(conf_row, variable=self.conf_var,
                        maximum=100, length=300,
                        style="Accent.Horizontal.TProgressbar").pack(fill="x", pady=4)

        self.conf_lbl = tk.Label(conf_row, text="0.00 %",
                                 font=("Courier New", 11, "bold"),
                                 bg=P["panel"], fg=P["accent2"])
        self.conf_lbl.pack(anchor="e")

        # Top-5
        tk.Frame(right, bg=P["border"], height=1).pack(fill="x", padx=16, pady=10)
        tk.Label(right, text="TOP-5 PROBABILITIES",
                 font=("Courier New", 9, "bold"),
                 bg=P["panel"], fg=P["subtext"]).pack(anchor="w", padx=16)

        top5_frame = tk.Frame(right, bg=P["panel"])
        top5_frame.pack(fill="x", padx=16, pady=6)
        self._top5_bars = []
        for _ in range(5):
            row = tk.Frame(top5_frame, bg=P["panel"])
            row.pack(fill="x", pady=2)
            name = tk.Label(row, text="—", width=22, anchor="w",
                            font=("Courier New", 8),
                            bg=P["panel"], fg=P["text"])
            name.pack(side="left")
            bar = ttk.Progressbar(row, maximum=100, length=110,
                                  style="Accent.Horizontal.TProgressbar")
            bar.pack(side="left", padx=4)
            pct = tk.Label(row, text="0%", width=5, anchor="e",
                           font=("Courier New", 8),
                           bg=P["panel"], fg=P["subtext"])
            pct.pack(side="left")
            self._top5_bars.append((name, bar, pct))

        # 32×32 thumbnail
        tk.Frame(right, bg=P["border"], height=1).pack(fill="x", padx=16, pady=10)
        tk.Label(right, text="32x32 INPUT TO MODEL",
                 font=("Courier New", 9, "bold"),
                 bg=P["panel"], fg=P["subtext"]).pack(anchor="w", padx=16)
        self._thumb_label = tk.Label(right, bg=P["surface"],
                                     width=96, height=96)
        self._thumb_label.pack(pady=6)

        # Style progress bars
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Accent.Horizontal.TProgressbar",
                        troughcolor=P["border"], background=P["accent"],
                        bordercolor=P["border"], lightcolor=P["accent"],
                        darkcolor=P["accent"])

    # ── Button factory ─────────────────────────────────────
    def _btn(self, parent, text, cmd, bg, fg=None):
        P = self.P
        return tk.Button(parent, text=text, command=cmd,
                         font=("Courier New", 10, "bold"),
                         bg=bg, fg=fg or P["text"],
                         bd=0, padx=14, pady=6,
                         cursor="hand2", relief="flat",
                         activebackground=P["accent2"])

    # ── File Upload ────────────────────────────────────────
    def _open_file(self):
        path = filedialog.askopenfilename(
            title="Select a traffic-sign image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.ppm *.tiff *.gif"),
                       ("All files", "*.*")])
        if not path:
            return
        try:
            self.uploaded_img = Image.open(path).convert("RGB")
            preview = self.uploaded_img.copy()
            preview.thumbnail((PREVIEW_SIZE, PREVIEW_SIZE), Image.LANCZOS)
            tk_img = ImageTk.PhotoImage(preview)
            self._preview_label.configure(image=tk_img, text="")
            self._preview_label.image = tk_img
            self._preview_label.place(relx=0.5, rely=0.5, anchor="center")
            self._filename_var.set(f"{os.path.basename(path)}")
            self._clear_results()
        except Exception as ex:
            messagebox.showerror("Error", f"Cannot open image:\n{ex}")

    # ── Classify ───────────────────────────────────────────
    def _classify(self):
        if self.uploaded_img is None:
            messagebox.showwarning("No Image", "Please upload an image first.")
            return

        pred, conf, probs = run_inference(self.model, self.uploaded_img)

        # Thumbnail
        thumb = self.uploaded_img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
        thumb_disp = thumb.resize((96, 96), Image.NEAREST)
        tk_thumb = ImageTk.PhotoImage(thumb_disp)
        self._thumb_label.configure(image=tk_thumb, text="")
        self._thumb_label.image = tk_thumb

        # Results
        class_name = CLASS_NAMES.get(pred, f"Class {pred}")
        self.pred_icon.configure(text="🚦")
        self.pred_label.configure(text=class_name)
        self.pred_class.configure(text=f"Class  {pred:02d}")
        self.conf_var.set(conf)
        self.conf_lbl.configure(text=f"{conf:.2f} %")

        # Top-5
        top5_idx = np.argsort(probs)[::-1][:5]
        for i, (name_lbl, bar, pct_lbl) in enumerate(self._top5_bars):
            idx = top5_idx[i]
            p   = float(probs[idx]) * 100
            lbl = CLASS_NAMES.get(idx, f"Class {idx}")
            if len(lbl) > 22:
                lbl = lbl[:20] + "..."
            name_lbl.configure(text=lbl)
            bar["value"] = p
            pct_lbl.configure(text=f"{p:.1f}%")

    # ── Clear ──────────────────────────────────────────────
    def _clear_all(self):
        self.uploaded_img = None
        self._preview_label.configure(image="",
                                      text="Click to upload\na traffic sign image")
        self._preview_label.image = None
        self._filename_var.set("No file selected")
        self._clear_results()

    def _clear_results(self):
        self.pred_icon.configure(text="?")
        self.pred_label.configure(text="—")
        self.pred_class.configure(text="Class  —")
        self.conf_var.set(0)
        self.conf_lbl.configure(text="0.00 %")
        self._thumb_label.configure(image="", text="")
        self._thumb_label.image = None
        for name_lbl, bar, pct_lbl in self._top5_bars:
            name_lbl.configure(text="—")
            bar["value"] = 0
            pct_lbl.configure(text="0%")


# ══════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = TrafficSignApp()
    app.mainloop()