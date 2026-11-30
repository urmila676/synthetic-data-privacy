"""Password-only authentication for Synthetic Data."""
from __future__ import annotations

import base64
import hashlib
import hmac
import re
import sqlite3
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "users.sqlite3"


def _connect():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=60000")
    # New accounts do not require a phone number. Migrate an older local DB
    # whose phone column was NOT NULL so multiple password-only accounts work.
    info = conn.execute("PRAGMA table_info(users)").fetchall()
    if not info:
        conn.execute("""CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            username TEXT NOT NULL COLLATE NOCASE UNIQUE,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )""")
    else:
        columns = {row["name"]: row for row in info}
        if "phone" in columns:
            phone_not_null = bool(columns["phone"]["notnull"])
            if phone_not_null:
                conn.execute("ALTER TABLE users RENAME TO users_legacy")
                conn.execute("""CREATE TABLE users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    full_name TEXT NOT NULL,
                    username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )""")
                conn.execute("""INSERT INTO users(id, full_name, username, password_hash, created_at)
                    SELECT id, full_name, username, password_hash, created_at FROM users_legacy""")
                conn.execute("DROP TABLE users_legacy")
        elif "password_hash" not in columns:
            raise RuntimeError("The existing users table has an unsupported schema.")
    conn.execute("""CREATE TABLE IF NOT EXISTS login_attempts (
        username TEXT NOT NULL,
        attempted_at INTEGER NOT NULL,
        success INTEGER NOT NULL DEFAULT 0
    )""")
    conn.commit()
    return conn


def _password_valid(password: str) -> tuple[bool, str]:
    if len(password) < 8:
        return False, "Use at least 8 characters."
    if not re.search(r"[A-Z]", password):
        return False, "Add at least one uppercase letter."
    if not re.search(r"[a-z]", password):
        return False, "Add at least one lowercase letter."
    if not re.search(r"\d", password):
        return False, "Add at least one number."
    if not re.search(r"[^A-Za-z0-9]", password):
        return False, "Add at least one special character."
    return True, ""


def _hash_password(password: str) -> str:
    salt = __import__("os").urandom(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)
    return "scrypt$" + base64.b64encode(salt).decode() + "$" + base64.b64encode(digest).decode()


def _verify_password(password: str, stored: str) -> bool:
    try:
        algorithm, salt_b64, digest_b64 = stored.split("$", 2)
        if algorithm != "scrypt":
            return False
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(digest_b64)
        actual = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def _too_many_attempts(username: str) -> bool:
    now = int(time.time())
    with _connect() as conn:
        conn.execute("DELETE FROM login_attempts WHERE attempted_at < ?", (now - 900,))
        count = conn.execute(
            "SELECT COUNT(*) FROM login_attempts WHERE username=? AND success=0 AND attempted_at>=?",
            (username, now - 900),
        ).fetchone()[0]
    return count >= 5


def _record_attempt(username: str, success: bool):
    with _connect() as conn:
        conn.execute(
            "INSERT INTO login_attempts(username, attempted_at, success) VALUES(?,?,?)",
            (username, int(time.time()), int(success)),
        )


def _set_user(user):
    st.session_state["auth_user"] = {
        "id": user["id"], "full_name": user["full_name"], "username": user["username"]
    }
    st.session_state["auth_authenticated"] = True
    st.session_state.pop("auth_view", None)
    st.rerun()


def _auth_css():
    st.markdown("""
    <style>
    :root{--auth-bg:#08090d;--auth-card:#11151d;--auth-text:#f4f5f7;--auth-muted:#a7afbd;--auth-red:#e11d48}
    .stApp{background:radial-gradient(ellipse at 10% 0%,rgba(225,29,72,.17),transparent 34%),radial-gradient(ellipse at 95% 35%,rgba(192,192,205,.08),transparent 30%),var(--auth-bg)}
    .block-container{max-width:900px;padding-top:2.6rem;padding-bottom:3rem}
    .auth-brand{position:relative;overflow:hidden;border:1px solid rgba(218,224,235,.17);border-radius:26px;padding:2.5rem 2.6rem 2.15rem;background:linear-gradient(135deg,rgba(27,31,41,.97),rgba(13,15,21,.98) 68%,rgba(39,13,24,.94));box-shadow:0 24px 70px rgba(0,0,0,.38),inset 0 1px rgba(255,255,255,.06);margin-bottom:1.45rem}
    .auth-brand:before{content:'';position:absolute;width:280px;height:280px;right:-100px;top:-150px;border-radius:50%;background:rgba(225,29,72,.22);filter:blur(48px)}
    .auth-brand:after{content:'';position:absolute;left:0;bottom:0;width:100%;height:2px;background:linear-gradient(90deg,transparent,#e11d48 35%,#c5c9d2 72%,transparent);opacity:.8}
    .auth-kicker{display:inline-flex;align-items:center;gap:8px;border:1px solid rgba(225,29,72,.38);background:rgba(225,29,72,.10);border-radius:30px;padding:6px 12px;color:#ff8ba5;font-size:.76rem;font-weight:700;letter-spacing:.12em;text-transform:uppercase;margin-bottom:1.15rem}
    .auth-kicker span{width:7px;height:7px;border-radius:50%;background:#fb315d;box-shadow:0 0 12px #fb315d}
    .auth-title{font-size:clamp(2.5rem,6vw,3.35rem);line-height:1.04;font-weight:850;letter-spacing:-.055em;color:#f7f7fa;margin:0}
    .auth-title em{font-style:normal;color:#f43f67}
    .auth-sub{color:#b8c0cd;margin-top:.75rem;font-size:1.08rem;letter-spacing:.01em}
    .auth-welcome{font-size:1.18rem;color:#f4f5f7;font-weight:700;margin-top:1.65rem}
    .auth-description{color:#aeb6c3;margin-top:.35rem;font-size:1rem}
    .auth-features{display:flex;flex-wrap:wrap;gap:9px;margin-top:1.45rem}
    .auth-feature{font-size:.78rem;color:#d8dce4;border:1px solid rgba(210,216,228,.14);background:rgba(255,255,255,.035);padding:7px 11px;border-radius:30px}
    div.stButton>button{border-radius:12px!important;min-height:48px;font-weight:650!important;transition:all .18s ease!important}
    div.stButton>button[kind=primary]{background:linear-gradient(110deg,#e11d48,#be123c)!important;border:1px solid #f43f67!important;color:white!important;box-shadow:0 8px 22px rgba(225,29,72,.22)}
    div.stButton>button[kind=primary]:hover{transform:translateY(-2px);box-shadow:0 12px 28px rgba(225,29,72,.34)}
    div.stButton>button:not([kind=primary]){background:linear-gradient(135deg,#191d26,#11141b)!important;border:1px solid rgba(210,216,228,.22)!important;color:#f1f3f7!important}
    div.stButton>button:not([kind=primary]):hover{border-color:rgba(244,63,103,.7)!important;color:#ff9ab0!important}
    input{border-radius:10px!important}
    div[data-testid="stForm"]{border:1px solid rgba(210,216,228,.13);border-radius:18px;padding:1.2rem;background:rgba(17,21,29,.72)}

    /* Cosmic Latte / Mocha Cream / Deep Burgundy */
    :root{--auth-bg:#171315;--auth-card:#30262a;--auth-text:#E8DCC6;--auth-muted:#B7A89A;--auth-red:#720E37}
    .stApp{background:radial-gradient(ellipse at 12% 0%,rgba(114,14,55,.30),transparent 38%),#171315!important;color:#E8DCC6}
    .auth-brand{background:linear-gradient(135deg,#30262a,#211a1e 72%,#351e29);border-color:rgba(232,220,198,.22);box-shadow:0 24px 70px rgba(0,0,0,.30),inset 0 1px rgba(232,220,198,.06)}
    .auth-brand:before{background:rgba(114,14,55,.34)}
    .auth-brand:after{background:linear-gradient(90deg,transparent,#720E37 35%,#B7A89A 72%,transparent)}
    .auth-kicker{border-color:rgba(183,168,154,.42);background:rgba(114,14,55,.25);color:#E8DCC6}
    .auth-kicker span{background:#B7A89A;box-shadow:0 0 12px rgba(183,168,154,.65)}
    .auth-title,.auth-welcome{color:#E8DCC6}
    .auth-title em{color:#B7A89A}
    .auth-sub,.auth-description{color:#B7A89A}
    .auth-feature{color:#E8DCC6;border-color:rgba(232,220,198,.18);background:rgba(232,220,198,.045)}
    div.stButton>button[kind=primary]{background:#720E37!important;border-color:#720E37!important;color:#E8DCC6!important;box-shadow:0 8px 22px rgba(114,14,55,.28)}
    div.stButton>button[kind=primary]:hover{background:#8b1b49!important;border-color:#8b1b49!important}
    div.stButton>button:not([kind=primary]){background:#30262a!important;border-color:rgba(232,220,198,.24)!important;color:#E8DCC6!important}
    div.stButton>button:not([kind=primary]):hover{border-color:#B7A89A!important;color:#E8DCC6!important}
    div[data-testid="stForm"]{border-color:rgba(232,220,198,.18);background:rgba(48,38,42,.76)}
    .stTextInput input{background:#30262a!important;color:#E8DCC6!important;border-color:rgba(232,220,198,.25)!important}
    [data-testid="stCaptionContainer"]{color:#B7A89A!important}
    
/* Improve login and registration text visibility */
.stApp label,
.stApp label p,
.stApp [data-testid="stWidgetLabel"],
.stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stCheckbox"] label,
.stApp [data-testid="stCheckbox"] label p {
    color: #E8DCC6 !important;
}

/* Make input text and placeholders readable */
.stTextInput input {
    color: #E8DCC6 !important;
    caret-color: #E8DCC6 !important;
}

.stTextInput input::placeholder {
    color: #B7A89A !important;
    opacity: 1 !important;
}

    </style>
    """, unsafe_allow_html=True)


def _brand():
    st.markdown("""
    <section class="auth-brand">
      <div class="auth-kicker"><span></span> PRIVATE DATA. POWERFUL POSSIBILITIES.</div>
      <h1 class="auth-title">Synthetic <em>Data</em></h1>
      <div class="auth-sub">Generative AI for Synthetic Data</div>
      <div class="auth-welcome">Welcome to a smarter way to work with data.</div>
      <div class="auth-description">Generate smarter. Protect privacy. Unlock possibilities.</div>
      <div class="auth-features"><span class="auth-feature">✦ AI-powered generation</span><span class="auth-feature">◈ Privacy-conscious workflows</span><span class="auth-feature">⌁ Insightful data analysis</span></div>
    </section>""", unsafe_allow_html=True)


def _registration():
    st.subheader("Create your account")
    st.caption("A few details and you're ready to get started.")
    with st.form("register_form"):
        full_name = st.text_input("Full name", placeholder="Enter your name")
        username = st.text_input("Username", placeholder="Choose a unique username")
        password = st.text_input("Password", type="password", placeholder="Create a strong password")
        confirm = st.text_input("Confirm password", type="password", placeholder="Re-enter your password")
        if password:
            checks = [len(password) >= 8, bool(re.search(r"[A-Z]", password)),
                      bool(re.search(r"[a-z]", password)), bool(re.search(r"\d", password)),
                      bool(re.search(r"[^A-Za-z0-9]", password))]
            score = sum(checks)
            strength = ["Very weak", "Weak", "Fair", "Good", "Strong", "Very strong"][score]
            st.progress(score / 5, text=f"Password strength: {strength}")
        submitted = st.form_submit_button("Create my account", type="primary", use_container_width=True)
    if submitted:
        valid, reason = _password_valid(password)
        if not full_name.strip() or not username.strip():
            st.error("Enter your full name and username.")
        elif not re.fullmatch(r"[A-Za-z0-9_.-]{3,30}", username.strip()):
            st.error("Username must be 3–30 characters and use letters, numbers, dot, underscore or hyphen.")
        elif not valid:
            st.error(reason)
        elif password != confirm:
            st.error("Passwords do not match.")
        else:
            try:
                with _connect() as conn:
                    conn.execute("INSERT INTO users(full_name,username,password_hash) VALUES(?,?,?)",
                                 (full_name.strip(), username.strip(), _hash_password(password)))
                    user = conn.execute("SELECT * FROM users WHERE username=?", (username.strip(),)).fetchone()
                _set_user(user)
            except sqlite3.IntegrityError:
                st.error("That username is already taken. Please choose another.")
    if st.button("← Back to sign in", key="register_back"):
        st.session_state["auth_view"] = "login"
        st.rerun()


def _password_login():
    st.subheader("Sign in to your workspace")
    st.caption("Welcome back. Enter your account details to continue.")
    with st.form("password_login_form"):
        username = st.text_input("Username", placeholder="Your username")
        password = st.text_input("Password", type="password", placeholder="Your password")
        remember = st.checkbox("Remember me for this browser session", value=False)
        submitted = st.form_submit_button("Sign in securely", type="primary", use_container_width=True)
    if submitted:
        key = username.strip()
        if _too_many_attempts(key):
            st.error("Too many unsuccessful attempts. Try again in 15 minutes.")
            return
        with _connect() as conn:
            user = conn.execute("SELECT * FROM users WHERE username=?", (key,)).fetchone()
        success = bool(user and _verify_password(password, user["password_hash"]))
        _record_attempt(key, success)
        if success:
            st.session_state["auth_remember_requested"] = remember
            _set_user(user)
        else:
            st.error("Invalid username or password.")
    if st.button("Create an account", key="login_create_account", use_container_width=True):
        st.session_state["auth_view"] = "register"
        st.rerun()


def render_auth_gate() -> bool:
    """Return True only for an authenticated user."""
    _connect().close()
    if st.session_state.get("auth_authenticated") and st.session_state.get("auth_user"):
        return True
    _auth_css()
    _brand()
    view = st.session_state.get("auth_view", "login")
    if view == "register":
        _registration()
    else:
        # Login is always the first screen, including after a hot reload that
        # may leave an older "home" value in Streamlit session state.
        _password_login()
    st.markdown("<div style='text-align:center;color:#737d8c;font-size:.78rem;margin-top:2rem'>SYNTHETIC DATA&nbsp; · &nbsp; SECURE ACCESS</div>", unsafe_allow_html=True)
    return False


def render_profile_bar():
    user = st.session_state.get("auth_user", {})
    if not user:
        return
    col1, col2 = st.columns([5, 1])
    with col1:
        st.caption(f"Signed in as **{user.get('full_name', user.get('username', 'User'))}** (@{user.get('username','')})")
    with col2:
        if st.button("Log out", key="auth_logout", use_container_width=True):
            for key in list(st.session_state.keys()):
                st.session_state.pop(key, None)
            st.rerun()
