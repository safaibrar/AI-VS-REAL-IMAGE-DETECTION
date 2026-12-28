
import customtkinter as ctk
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageOps
import tensorflow as tf
import numpy as np
from pathlib import Path
from datetime import datetime
import json
import hashlib
import secrets
import hmac
import re


# =========================================================
# 1. APPLICATION SETTINGS
# =========================================================

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

BASE = Path(__file__).parent
MODEL_PATH = BASE / "models" / "full_50000_model.keras"

DATA_DIR = BASE / "AI_vs_Real_Detector_data"
DATA_DIR.mkdir(exist_ok=True)

USERS_FILE = DATA_DIR / "users.json"

IMG_SIZE = 128
PASSWORD_ITERATIONS = 310000

theme_mode = "dark"

THEMES = {
    "dark": {
        "BG": "#090615",
        "SIDEBAR": "#100B20",
        "TOPBAR": "#17102A",
        "CARD": "#19112D",
        "HERO": "#25143D",
        "BORDER": "#7040A5",
        "ACCENT": "#A855F7",
        "HOVER": "#9333EA",
        "SECONDARY": "#C084FC",
        "WHITE": "#F8F3FF",
        "MUTED": "#B9A9CE",
        "RED": "#FF6B81",
        "GREEN": "#C084FC",
        "BLUE": "#8B5CF6",
        "BUTTON_TEXT": "#FFFFFF",
        "INPUT": "#211638"
    },

    "light": {
        "BG": "#F7F3FF",
        "SIDEBAR": "#EDE4FA",
        "TOPBAR": "#FFFFFF",
        "CARD": "#FFFFFF",
        "HERO": "#E9D8FF",
        "BORDER": "#D6B9F5",
        "ACCENT": "#9333EA",
        "HOVER": "#7E22CE",
        "SECONDARY": "#A855F7",
        "WHITE": "#32134F",
        "MUTED": "#765D8D",
        "RED": "#DC4260",
        "GREEN": "#9333EA",
        "BLUE": "#7C3AED",
        "BUTTON_TEXT": "#FFFFFF",
        "INPUT": "#F2EBFC"
    }
}


def apply_theme_variables():
    global BG, SIDEBAR, TOPBAR, CARD, HERO
    global BORDER, ACCENT, HOVER, SECONDARY
    global WHITE, MUTED, RED, GREEN, BLUE
    global BUTTON_TEXT, INPUT

    colors = THEMES[theme_mode]

    BG = colors["BG"]
    SIDEBAR = colors["SIDEBAR"]
    TOPBAR = colors["TOPBAR"]
    CARD = colors["CARD"]
    HERO = colors["HERO"]
    BORDER = colors["BORDER"]
    ACCENT = colors["ACCENT"]
    HOVER = colors["HOVER"]
    SECONDARY = colors["SECONDARY"]
    WHITE = colors["WHITE"]
    MUTED = colors["MUTED"]
    RED = colors["RED"]
    GREEN = colors["GREEN"]
    BLUE = colors["BLUE"]
    BUTTON_TEXT = colors["BUTTON_TEXT"]
    INPUT = colors["INPUT"]


apply_theme_variables()


# =========================================================
# 2. LOAD TRAINED MODEL
# =========================================================

model = None
model_error = None

try:
    if MODEL_PATH.exists():
        model = tf.keras.models.load_model(str(MODEL_PATH))

        print("Model loaded successfully!")
        print("Model:", MODEL_PATH)
        print("Input shape:", model.input_shape)

    else:
        model_error = f"Model file not found: {MODEL_PATH}"
        print(model_error)

except Exception as e:
    model_error = str(e)
    print("Model loading error:", e)


# =========================================================
# 3. USER DATA AND PASSWORD SECURITY
# =========================================================

current_user = None
history = []


def load_users():
    if not USERS_FILE.exists():
        return {}

    try:
        with open(USERS_FILE, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return {}


def save_users(users):
    with open(USERS_FILE, "w", encoding="utf-8") as file:
        json.dump(users, file, indent=4)


def hash_password(password, salt=None):
    if salt is None:
        salt = secrets.token_bytes(16)

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PASSWORD_ITERATIONS
    )

    return salt.hex(), password_hash.hex()


def verify_password(password, saved_salt, saved_hash):
    salt = bytes.fromhex(saved_salt)

    _, password_hash = hash_password(password, salt)

    return hmac.compare_digest(password_hash, saved_hash)


def register_user(username, password):
    username = username.strip()

    if not re.fullmatch(r"[A-Za-z0-9_]{3,20}", username):
        messagebox.showerror(
            "Invalid Username",
            "Username must be 3-20 characters.\n"
            "Use only letters, numbers and underscore."
        )
        return False

    if len(password) < 8:
        messagebox.showerror(
            "Weak Password",
            "Password must contain at least 8 characters."
        )
        return False

    users = load_users()
    key = username.lower()

    if key in users:
        messagebox.showerror(
            "Account Exists",
            "This username is already registered."
        )
        return False

    salt, password_hash = hash_password(password)

    users[key] = {
        "display_name": username,
        "salt": salt,
        "password_hash": password_hash
    }

    save_users(users)

    messagebox.showinfo(
        "Success",
        "Account created successfully!\nYou can now log in."
    )

    return True


def authenticate_user(username, password):
    users = load_users()
    key = username.strip().lower()

    if key not in users:
        return False

    account = users[key]

    return verify_password(
        password,
        account["salt"],
        account["password_hash"]
    )


# =========================================================
# 4. USER-SPECIFIC HISTORY
# =========================================================

def get_history_file():
    user_key = hashlib.sha256(
        current_user.lower().encode("utf-8")
    ).hexdigest()[:20]

    return DATA_DIR / f"history_{user_key}.json"


def load_history():
    global history

    history = []

    if current_user is None:
        return

    file_path = get_history_file()

    if not file_path.exists():
        return

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            history = json.load(file)
    except Exception as e:
        print("History loading error:", e)


def save_history():
    if current_user is None:
        return

    try:
        with open(
            get_history_file(),
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(history, file, indent=4)

    except Exception as e:
        print("History saving error:", e)


def get_counts():
    real_count = sum(
        1 for item in history
        if item["result"] == "Real"
    )

    ai_count = sum(
        1 for item in history
        if item["result"] == "AI Generated"
    )

    return len(history), real_count, ai_count


# =========================================================
# 5. MAIN APPLICATION WINDOW
# =========================================================

app = ctk.CTk()

app.title("AI VS REAL Image Detection")
app.geometry("1450x850")
app.minsize(1100, 700)
app.configure(fg_color=BG)


def clear_window():
    for widget in app.winfo_children():
        widget.destroy()


def make_button(parent, text, command, width=200, height=45,
                color=None, hover=None):

    return ctk.CTkButton(
        parent,
        text=text,
        command=command,
        width=width,
        height=height,
        corner_radius=12,
        fg_color=color or ACCENT,
        hover_color=hover or HOVER,
        text_color=BUTTON_TEXT,
        font=("Arial", 15, "bold")
    )


def make_entry(parent, placeholder, show=None):
    return ctk.CTkEntry(
        parent,
        width=320,
        height=48,
        placeholder_text=placeholder,
        show=show,
        font=("Arial", 15),
        fg_color=INPUT,
        border_color=BORDER,
        text_color=WHITE,
        placeholder_text_color=MUTED,
        corner_radius=12
    )


# =========================================================
# 6. CUSTOM AI CHIP LOGO
# =========================================================

def create_ai_chip_logo(parent, size=100):

    bg_color = CARD

    canvas = tk.Canvas(
        parent,
        width=size,
        height=size,
        bg=bg_color,
        highlightthickness=0,
        bd=0
    )

    # Main chip body
    canvas.create_rectangle(
        size * 0.29, size * 0.29,
        size * 0.71, size * 0.71,
        fill=CARD,
        outline=ACCENT,
        width=3
    )

    # Inner chip border
    canvas.create_rectangle(
        size * 0.37, size * 0.37,
        size * 0.63, size * 0.63,
        outline=SECONDARY,
        width=2
    )

    # Circuit pins
    for p in (0.38, 0.50, 0.62):

        # Top
        canvas.create_line(
            size * p, size * 0.29,
            size * p, size * 0.12,
            fill=ACCENT,
            width=3
        )

        # Bottom
        canvas.create_line(
            size * p, size * 0.71,
            size * p, size * 0.88,
            fill=ACCENT,
            width=3
        )

        # Left
        canvas.create_line(
            size * 0.29, size * p,
            size * 0.12, size * p,
            fill=ACCENT,
            width=3
        )

        # Right
        canvas.create_line(
            size * 0.71, size * p,
            size * 0.88, size * p,
            fill=ACCENT,
            width=3
        )

    # AI letters
    canvas.create_text(
        size * 0.50,
        size * 0.51,
        text="AI",
        fill=WHITE,
        font=("Arial", max(10, int(size * 0.19)), "bold")
    )

    return canvas


# =========================================================
# 7. LOGIN SCREEN
# =========================================================

def show_login_screen():
    clear_window()
    app.title("AI VS REAL - Login")
    app.configure(fg_color=BG)

    frame = ctk.CTkFrame(
        app,
        fg_color=BG,
        corner_radius=0
    )
    frame.pack(fill="both", expand=True)

    card = ctk.CTkFrame(
        frame,
        fg_color=CARD,
        corner_radius=24,
        border_width=1,
        border_color=BORDER,
        width=440,
        height=580
    )
    card.place(relx=0.5, rely=0.5, anchor="center")
    card.pack_propagate(False)

    create_ai_chip_logo(card, 105).pack(pady=(18, 0))

    ctk.CTkLabel(
        card,
        text="AI VS REAL",
        font=("Arial", 31, "bold"),
        text_color=WHITE
    ).pack(pady=(0, 5))

    ctk.CTkLabel(
        card,
        text="Image Detection System",
        font=("Arial", 16),
        text_color=MUTED
    ).pack(pady=(0, 30))

    username_entry = make_entry(card, "Username")
    username_entry.pack(pady=10)

    password_entry = make_entry(card, "Password", show="*")
    password_entry.pack(pady=10)

    def login():
        username = username_entry.get().strip()
        password = password_entry.get()

        if not username or not password:
            messagebox.showwarning(
                "Missing Information",
                "Please enter username and password."
            )
            return

        if authenticate_user(username, password):
            users = load_users()

            global current_user
            current_user = users[username.lower()]["display_name"]

            load_history()
            build_main_application()

        else:
            messagebox.showerror(
                "Login Failed",
                "Incorrect username or password."
            )

    make_button(
        card,
        "LOGIN",
        login,
        width=320,
        height=48
    ).pack(pady=(22, 12))

    ctk.CTkLabel(
        card,
        text="Don't have an account?",
        text_color=MUTED,
        font=("Arial", 14)
    ).pack(pady=(12, 5))

    ctk.CTkButton(
        card,
        text="Create New Account",
        width=220,
        height=40,
        fg_color="transparent",
        hover_color=BORDER,
        text_color=ACCENT,
        command=show_signup_screen
    ).pack(pady=(0, 15))

    password_entry.bind("<Return>", lambda event: login())
    username_entry.bind(
        "<Return>",
        lambda event: password_entry.focus()
    )

    username_entry.focus()


# =========================================================
# 8. SIGNUP SCREEN
# =========================================================

def show_signup_screen():
    clear_window()
    app.title("AI VS REAL - Registration")
    app.configure(fg_color=BG)

    frame = ctk.CTkFrame(
        app,
        fg_color=BG,
        corner_radius=0
    )
    frame.pack(fill="both", expand=True)

    card = ctk.CTkFrame(
        frame,
        fg_color=CARD,
        corner_radius=24,
        border_width=1,
        border_color=BORDER,
        width=450,
        height=630
    )
    card.place(relx=0.5, rely=0.5, anchor="center")
    card.pack_propagate(False)

    create_ai_chip_logo(card, 95).pack(pady=(15, 0))

    ctk.CTkLabel(
        card,
        text="Create Account",
        font=("Arial", 29, "bold"),
        text_color=WHITE
    ).pack(pady=5)

    ctk.CTkLabel(
        card,
        text="Register to use AI VS REAL",
        font=("Arial", 15),
        text_color=MUTED
    ).pack(pady=(0, 22))

    username_entry = make_entry(card, "Choose Username")
    username_entry.pack(pady=9)

    password_entry = make_entry(
        card,
        "Create Password",
        show="*"
    )
    password_entry.pack(pady=9)

    confirm_entry = make_entry(
        card,
        "Confirm Password",
        show="*"
    )
    confirm_entry.pack(pady=9)

    def signup():
        username = username_entry.get().strip()
        password = password_entry.get()
        confirm = confirm_entry.get()

        if not username or not password or not confirm:
            messagebox.showwarning(
                "Missing Information",
                "Please complete all fields."
            )
            return

        if password != confirm:
            messagebox.showerror(
                "Password Error",
                "Passwords do not match."
            )
            return

        if register_user(username, password):
            show_login_screen()

    make_button(
        card,
        "CREATE ACCOUNT",
        signup,
        width=320,
        height=48
    ).pack(pady=(22, 12))

    ctk.CTkButton(
        card,
        text="Back to Login",
        width=220,
        height=40,
        fg_color="transparent",
        hover_color=BORDER,
        text_color=ACCENT,
        command=show_login_screen
    ).pack(pady=8)


# =========================================================
# 9. MAIN APPLICATION
# =========================================================

def build_main_application():
    clear_window()

    app.title("AI VS REAL Image Detection")
    app.configure(fg_color=BG)

    current_page = getattr(app, "current_page", "Dashboard")

    sidebar = ctk.CTkFrame(
        app,
        width=245,
        corner_radius=0,
        fg_color=SIDEBAR
    )
    sidebar.pack(side="left", fill="y")
    sidebar.pack_propagate(False)

    main = ctk.CTkFrame(
        app,
        fg_color=BG,
        corner_radius=0
    )
    main.pack(side="right", fill="both", expand=True)

    # -----------------------------------------------------
    # SIDEBAR HEADER
    # -----------------------------------------------------

    create_ai_chip_logo(sidebar, 88).pack(pady=(20, 2))

    ctk.CTkLabel(
        sidebar,
        text="AI VS REAL",
        font=("Arial", 25, "bold"),
        text_color=WHITE
    ).pack()

    ctk.CTkLabel(
        sidebar,
        text="Image Detection",
        font=("Arial", 15),
        text_color=MUTED
    ).pack(pady=(0, 20))

    ctk.CTkLabel(
        sidebar,
        text=f"Welcome, {current_user}",
        font=("Arial", 15, "bold"),
        text_color=ACCENT
    ).pack(pady=(0, 20))

    # -----------------------------------------------------
    # TOP BAR
    # -----------------------------------------------------

    topbar = ctk.CTkFrame(
        main,
        fg_color=TOPBAR,
        height=65,
        corner_radius=15
    )
    topbar.pack(fill="x", padx=18, pady=(15, 10))
    topbar.pack_propagate(False)

    page_title = ctk.CTkLabel(
        topbar,
        text=current_page,
        font=("Arial", 21, "bold"),
        text_color=WHITE
    )
    page_title.pack(side="left", padx=25, pady=15)

    # -----------------------------------------------------
    # CONTENT AREA
    # -----------------------------------------------------

    content = ctk.CTkFrame(
        main,
        fg_color=BG,
        corner_radius=0
    )
    content.pack(
        fill="both",
        expand=True,
        padx=20,
        pady=10
    )

    def clear_page(title):
        app.current_page = title
        page_title.configure(text=title)

        for widget in content.winfo_children():
            widget.destroy()

    # -----------------------------------------------------
    # THEME SWITCH
    # -----------------------------------------------------

    def toggle_theme():
        global theme_mode

        if theme_mode == "dark":
            theme_mode = "light"
            ctk.set_appearance_mode("light")
        else:
            theme_mode = "dark"
            ctk.set_appearance_mode("dark")

        apply_theme_variables()
        build_main_application()

    theme_text = (
        "☀  Day Mode"
        if theme_mode == "dark"
        else "☾  Night Mode"
    )

    ctk.CTkButton(
        topbar,
        text=theme_text,
        width=125,
        height=38,
        corner_radius=12,
        fg_color=ACCENT,
        hover_color=HOVER,
        text_color=BUTTON_TEXT,
        command=toggle_theme
    ).pack(side="right", padx=(5, 12), pady=12)

    # -----------------------------------------------------
    # LOGOUT
    # -----------------------------------------------------

    def logout():
        global current_user, history

        save_history()
        current_user = None
        history = []

        show_login_screen()

    ctk.CTkButton(
        topbar,
        text="Logout",
        width=95,
        height=38,
        corner_radius=12,
        fg_color="#B83255",
        hover_color="#D43E68",
        text_color="#FFFFFF",
        command=logout
    ).pack(side="right", padx=12, pady=12)

    # -----------------------------------------------------
    # STATISTICS CARD
    # -----------------------------------------------------

    def make_card(parent, title, value, color=None):
        card = ctk.CTkFrame(
            parent,
            fg_color=CARD,
            corner_radius=18,
            border_width=1,
            border_color=BORDER
        )

        card.pack(
            side="left",
            fill="both",
            expand=True,
            padx=8
        )

        ctk.CTkLabel(
            card,
            text=title,
            font=("Arial", 14),
            text_color=MUTED
        ).pack(pady=(22, 8))

        ctk.CTkLabel(
            card,
            text=value,
            font=("Arial", 27, "bold"),
            text_color=color or ACCENT
        ).pack(pady=(0, 22))

        return card

    # =====================================================
    # 10. DASHBOARD
    # =====================================================

    def dashboard():
        clear_page("Dashboard")

        total, real, ai = get_counts()

        hero = ctk.CTkFrame(
            content,
            fg_color=HERO,
            corner_radius=20,
            height=205,
            border_width=1,
            border_color=BORDER
        )
        hero.pack(fill="x", pady=(5, 18))
        hero.pack_propagate(False)

        ctk.CTkLabel(
            hero,
            text="Welcome to AI VS REAL",
            font=("Arial", 33, "bold"),
            text_color=WHITE
        ).pack(anchor="w", padx=35, pady=(35, 8))

        ctk.CTkLabel(
            hero,
            text=(
                "Detect whether an image is Real or AI-Generated\n"
                "using a trained MobileNetV2 deep learning model."
            ),
            font=("Arial", 17),
            text_color=MUTED,
            justify="left"
        ).pack(anchor="w", padx=35)

        stats = ctk.CTkFrame(
            content,
            fg_color="transparent"
        )
        stats.pack(fill="x", pady=5)

        make_card(stats, "Total Images Checked", str(total))
        make_card(stats, "Model", "MobileNetV2", BLUE)
        make_card(stats, "Real Images", str(real), GREEN)
        make_card(stats, "AI Generated", str(ai), SECONDARY)

        lower = ctk.CTkFrame(
            content,
            fg_color="transparent"
        )
        lower.pack(fill="both", expand=True, pady=18)

        quick = ctk.CTkFrame(
            lower,
            fg_color=CARD,
            corner_radius=18,
            border_width=1,
            border_color=BORDER
        )
        quick.pack(
            side="left",
            fill="both",
            expand=True,
            padx=(0, 9)
        )

        ctk.CTkLabel(
            quick,
            text="Quick Test",
            font=("Arial", 23, "bold"),
            text_color=WHITE
        ).pack(anchor="w", padx=25, pady=(25, 8))

        ctk.CTkLabel(
            quick,
            text="Upload a complete image to analyse it.",
            text_color=MUTED,
            font=("Arial", 15)
        ).pack(anchor="w", padx=25)

        ctk.CTkLabel(
            quick,
            text="⇧",
            font=("Arial", 65),
            text_color=ACCENT
        ).pack(pady=(20, 0))

        make_button(
            quick,
            "Choose Image",
            check_photo,
            width=210,
            height=48
        ).pack(pady=15)

        recent = ctk.CTkFrame(
            lower,
            fg_color=CARD,
            corner_radius=18,
            border_width=1,
            border_color=BORDER
        )
        recent.pack(
            side="right",
            fill="both",
            expand=True,
            padx=(9, 0)
        )

        ctk.CTkLabel(
            recent,
            text="Recent Activity",
            font=("Arial", 23, "bold"),
            text_color=WHITE
        ).pack(anchor="w", padx=25, pady=25)

        if not history:
            ctk.CTkLabel(
                recent,
                text="No predictions yet",
                text_color=MUTED,
                font=("Arial", 16)
            ).pack(pady=25)

        else:
            for item in history[-4:][::-1]:
                ctk.CTkLabel(
                    recent,
                    text=(
                        f"{item['name']} | "
                        f"{item['result']} | "
                        f"{item['confidence']:.1f}%"
                    ),
                    text_color=WHITE,
                    font=("Arial", 13)
                ).pack(anchor="w", padx=20, pady=9)

    # =====================================================
    # 11. CHECK IMAGE
    # =====================================================

    def check_photo():
        clear_page("Check Image")

        ctk.CTkLabel(
            content,
            text="Image Classification",
            font=("Arial", 27, "bold"),
            text_color=WHITE
        ).pack(anchor="w", pady=(5, 15))

        area = ctk.CTkFrame(
            content,
            fg_color=CARD,
            corner_radius=20,
            border_width=1,
            border_color=BORDER
        )
        area.pack(fill="both", expand=True)

        preview = ctk.CTkLabel(
            area,
            text="No Image Selected\n\nChoose a photo to begin",
            font=("Arial", 20),
            text_color=MUTED
        )
        preview.pack(pady=20)

        result_label = ctk.CTkLabel(
            area,
            text="Detection Result: Waiting",
            font=("Arial", 22, "bold"),
            text_color=ACCENT
        )
        result_label.pack(pady=12)

        confidence_label = ctk.CTkLabel(
            area,
            text="Model score: --",
            font=("Arial", 17),
            text_color=MUTED
        )
        confidence_label.pack(pady=8)

        scores_label = ctk.CTkLabel(
            area,
            text="REAL: --     AI GENERATED: --",
            font=("Arial", 15),
            text_color=MUTED
        )
        scores_label.pack(pady=5)

        def upload():
            path = filedialog.askopenfilename(
                filetypes=[
                    ("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp")
                ]
            )

            if not path:
                return

            if model is None:
                result_label.configure(
                    text="Model could not be loaded",
                    text_color=RED
                )
                confidence_label.configure(
                    text=model_error or "Check model file."
                )
                return

            try:
                # Load complete image
                image = Image.open(path)
                image = ImageOps.exif_transpose(image).convert("RGB")

                # Display image
                display = image.copy()
                display.thumbnail((450, 280))

                photo = ctk.CTkImage(
                    light_image=display,
                    dark_image=display,
                    size=display.size
                )

                preview.configure(image=photo, text="")
                preview.image = photo

                # Model preprocessing
                resized_image = image.resize(
                    (IMG_SIZE, IMG_SIZE),
                    Image.Resampling.BILINEAR
                )

                array = np.array(
                    resized_image,
                    dtype=np.float32
                )

                array = np.expand_dims(array, axis=0)

                # Model has its own Rescaling layer.
                # Do not normalize the image again.

                prediction = float(
                    model.predict(array, verbose=0)[0][0]
                )

                # Class 0 = REAL
                # Class 1 = AI GENERATED

                p_ai = prediction
                p_real = 1.0 - prediction

                if p_real >= p_ai:
                    result = "Real"
                    confidence = p_real * 100

                    result_label.configure(
                        text="Result: REAL IMAGE",
                        text_color=GREEN
                    )

                else:
                    result = "AI Generated"
                    confidence = p_ai * 100

                    result_label.configure(
                        text="Result: AI GENERATED",
                        text_color=BLUE
                    )

                confidence_label.configure(
                    text=f"Model score: {confidence:.2f}%"
                )

                scores_label.configure(
                    text=(
                        f"REAL: {p_real * 100:.2f}%"
                        f"     "
                        f"AI GENERATED: {p_ai * 100:.2f}%"
                    )
                )

                # Save prediction in user history
                history.append({
                    "name": Path(path).name,
                    "result": result,
                    "confidence": confidence,
                    "real_score": round(p_real * 100, 2),
                    "ai_score": round(p_ai * 100, 2),
                    "time": datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )
                })

                save_history()

            except Exception as e:
                result_label.configure(
                    text="Prediction Error",
                    text_color=RED
                )

                confidence_label.configure(
                    text=str(e)[:120]
                )

                print("Prediction error:", e)

        make_button(
            area,
            "＋  Choose Image",
            upload,
            width=230,
            height=50
        ).pack(pady=18)

        ctk.CTkLabel(
            area,
            text=(
                "The complete image will be analysed. "
                "No face cropping is performed."
            ),
            text_color=MUTED,
            font=("Arial", 14)
        ).pack(pady=5)

    # =====================================================
    # 12. HISTORY - SEPARATE ROUNDED CARDS
    # =====================================================

    def show_history():
        clear_page("History")

        header = ctk.CTkFrame(
            content,
            fg_color="transparent"
        )
        header.pack(fill="x", pady=(5, 15))

        ctk.CTkLabel(
            header,
            text="Prediction History",
            font=("Arial", 27, "bold"),
            text_color=WHITE
        ).pack(side="left")

        ctk.CTkLabel(
            header,
            text=f"{len(history)} Records",
            font=("Arial", 14, "bold"),
            text_color=ACCENT
        ).pack(side="right", padx=8)

        # Scrollable history area
        records_area = ctk.CTkScrollableFrame(
            content,
            fg_color="transparent",
            corner_radius=0,
            scrollbar_button_color=ACCENT,
            scrollbar_button_hover_color=HOVER
        )

        records_area.pack(
            fill="both",
            expand=True
        )

        if not history:

            empty_card = ctk.CTkFrame(
                records_area,
                fg_color=CARD,
                corner_radius=18,
                border_width=1,
                border_color=BORDER
            )

            empty_card.pack(
                fill="x",
                padx=5,
                pady=10
            )

            ctk.CTkLabel(
                empty_card,
                text="No prediction history available yet.",
                text_color=MUTED,
                font=("Arial", 16)
            ).pack(pady=35)

            return

        # Create separate card for every prediction
        for index, item in enumerate(history[::-1], start=1):

            is_real = item.get("result") == "Real"

            result_color = GREEN if is_real else BLUE

            result_text = (
                "REAL IMAGE" if is_real
                else "AI GENERATED"
            )

            record_card = ctk.CTkFrame(
                records_area,
                fg_color=CARD,
                corner_radius=18,
                border_width=1,
                border_color=BORDER
            )

            record_card.pack(
                fill="x",
                padx=5,
                pady=7
            )

            # Left section
            left_side = ctk.CTkFrame(
                record_card,
                fg_color="transparent"
            )

            left_side.pack(
                side="left",
                fill="both",
                expand=True,
                padx=(18, 8),
                pady=13
            )

            ctk.CTkLabel(
                left_side,
                text=f"#{index}   {item.get('name', 'Unknown image')}",
                font=("Arial", 15, "bold"),
                text_color=WHITE,
                anchor="w"
            ).pack(
                anchor="w",
                pady=(2, 6)
            )

            ctk.CTkLabel(
                left_side,
                text=f"Date: {item.get('time', 'Not available')}",
                font=("Arial", 12),
                text_color=MUTED,
                anchor="w"
            ).pack(anchor="w")

            # Right section
            right_side = ctk.CTkFrame(
                record_card,
                fg_color="transparent"
            )

            right_side.pack(
                side="right",
                padx=18,
                pady=12
            )

            # Result badge
            result_badge = ctk.CTkFrame(
                right_side,
                fg_color=HERO,
                corner_radius=12,
                border_width=1,
                border_color=result_color
            )

            result_badge.pack(anchor="e")

            ctk.CTkLabel(
                result_badge,
                text=result_text,
                font=("Arial", 12, "bold"),
                text_color=result_color
            ).pack(
                padx=13,
                pady=7
            )

            ctk.CTkLabel(
                right_side,
                text=f"Confidence: {item.get('confidence', 0):.2f}%",
                font=("Arial", 12, "bold"),
                text_color=WHITE
            ).pack(
                anchor="e",
                pady=(7, 0)
            )

    # =====================================================
    # 13. STATISTICS
    # =====================================================

    def show_statistics():
        clear_page("Statistics")

        total, real, ai = get_counts()

        ctk.CTkLabel(
            content,
            text="Detection Statistics",
            font=("Arial", 27, "bold"),
            text_color=WHITE
        ).pack(anchor="w", pady=20)

        stats = ctk.CTkFrame(
            content,
            fg_color="transparent"
        )
        stats.pack(fill="x", pady=10)

        make_card(stats, "Total Checked", str(total))
        make_card(stats, "Real Images", str(real), GREEN)
        make_card(stats, "AI Generated", str(ai), BLUE)

        ctk.CTkLabel(
            content,
            text=(
                "Classification based on the trained "
                "MobileNetV2 model."
            ),
            font=("Arial", 17),
            text_color=MUTED
        ).pack(pady=35)

    # =====================================================
    # 14. SETTINGS
    # =====================================================

    def show_settings():
        clear_page("Settings")

        ctk.CTkLabel(
            content,
            text="Application Settings",
            font=("Arial", 27, "bold"),
            text_color=WHITE
        ).pack(anchor="w", pady=20)

        box = ctk.CTkFrame(
            content,
            fg_color=CARD,
            corner_radius=18,
            border_width=1,
            border_color=BORDER
        )
        box.pack(fill="x", pady=15)

        ctk.CTkLabel(
            box,
            text="Appearance",
            font=("Arial", 20, "bold"),
            text_color=WHITE
        ).pack(anchor="w", padx=25, pady=(25, 10))

        theme_label = (
            "Switch to Day Mode"
            if theme_mode == "dark"
            else "Switch to Night Mode"
        )

        make_button(
            box,
            theme_label,
            toggle_theme,
            width=250
        ).pack(anchor="w", padx=25, pady=(5, 25))

        ctk.CTkLabel(
            content,
            text=f"Logged in as: {current_user}",
            text_color=ACCENT,
            font=("Arial", 17)
        ).pack(pady=10)

        ctk.CTkLabel(
            content,
            text="AI VS REAL Image Detection | Version 2.2",
            text_color=MUTED
        ).pack(pady=15)

        ctk.CTkLabel(
            content,
            text="Model: MobileNetV2",
            text_color=MUTED
        ).pack(pady=5)

    # =====================================================
    # 15. NAVIGATION - ROUNDED SQUARE BUTTONS
    # =====================================================

    def nav_button(name, command):

        button = ctk.CTkButton(
            sidebar,
            text=name,
            command=command,
            height=52,
            corner_radius=14,
            border_width=1,
            border_color=BORDER,
            fg_color=CARD,
            hover_color=HERO,
            text_color=WHITE,
            font=("Arial", 15, "bold"),
            anchor="w"
        )

        button.pack(
            fill="x",
            padx=15,
            pady=6
        )

        return button

    nav_button("⌂    Dashboard", dashboard)
    nav_button("▧    Check Image", check_photo)
    nav_button("◷    History", show_history)
    nav_button("▥    Statistics", show_statistics)
    nav_button("⚙    Settings", show_settings)

    # -----------------------------------------------------
    # SIDEBAR FOOTER
    # -----------------------------------------------------

    footer = ctk.CTkFrame(
        sidebar,
        fg_color=CARD,
        corner_radius=14,
        border_width=1,
        border_color=BORDER
    )

    footer.pack(
        side="bottom",
        fill="x",
        padx=15,
        pady=18
    )

    ctk.CTkLabel(
        footer,
        text="PURPLE NEON",
        font=("Arial", 12, "bold"),
        text_color=ACCENT
    ).pack(pady=(10, 2))

    ctk.CTkLabel(
        footer,
        text="AI IMAGE DETECTION",
        font=("Arial", 10, "bold"),
        text_color=MUTED
    ).pack(pady=(0, 10))

    # -----------------------------------------------------
    # RESTORE PREVIOUSLY OPEN PAGE
    # -----------------------------------------------------

    if current_page == "Check Image":
        check_photo()

    elif current_page == "History":
        show_history()

    elif current_page == "Statistics":
        show_statistics()

    elif current_page == "Settings":
        show_settings()

    else:
        dashboard()


# =========================================================
# 16. START APPLICATION
# =========================================================

show_login_screen()
app.mainloop()
