# Authentication setup

## What is included

- Password-only account creation with full name, unique username, password and confirmation.
- Username/password sign-in.
- Password strength checks and confirmation.
- Passwords hashed with Python `hashlib.scrypt` (never stored in plaintext).
- SQLite account storage in `data/users.sqlite3`.
- Login failure throttling (five failed attempts per username in a 15-minute window).
- Authenticated dashboard gate and logout control.
- No phone number, SMS, or OTP is required.

## Run locally

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Storage and account recovery

- User records are stored in the local SQLite database at `data/users.sqlite3`.
- Existing accounts from the earlier phone/OTP version are migrated automatically; their usernames and password hashes are preserved.
- Password recovery is administrator-managed because this password-only version does not collect an email address or phone number.
- The app uses Streamlit session state for the signed-in session. The “Remember me” option applies to the current browser session only.
- Before public production deployment, use HTTPS, a managed persistent database, secure server-side sessions, centralized rate limiting, monitoring, backups, and a security review.
