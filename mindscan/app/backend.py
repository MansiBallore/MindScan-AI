import os
import uuid
import hashlib
import hmac
import json
import re
import sqlite3
from datetime import datetime, timedelta
from functools import wraps

from flask import Flask, request, jsonify
from flask_cors import CORS

try:
    import jwt as pyjwt
    JWT_AVAILABLE = True
except ImportError:
    JWT_AVAILABLE = False

SECRET_KEY = os.getenv("SECRET_KEY", "mindscan-secret-key-change-in-production-2024")
TOKEN_EXPIRE_HOURS = 24
DB_PATH = "mental_health.db"

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

# SQLite setup
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        pw_hash TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS history (
        id TEXT PRIMARY KEY,
        email TEXT NOT NULL,
        text TEXT NOT NULL,
        text_preview TEXT NOT NULL,
        label TEXT NOT NULL,
        confidence REAL NOT NULL,
        timestamp TEXT NOT NULL
    )
    """)

    conn.commit()
    conn.close()

#Auth helpers
def _hash_password(password: str) -> str:
    salt = os.urandom(16).hex()
    hashed = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 100_000).hex()
    return f"{salt}${hashed}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        salt, hashed = stored.split("$")
        check = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 100_000).hex()
        return hmac.compare_digest(check, hashed)
    except Exception:
        return False


def _create_token(email: str) -> str:
    payload = {
        "sub": email,
        "exp": (datetime.utcnow() + timedelta(hours=TOKEN_EXPIRE_HOURS)).timestamp(),
        "iat": datetime.utcnow().timestamp(),
    }
    if JWT_AVAILABLE:
        return pyjwt.encode(payload, SECRET_KEY, algorithm="HS256")
    import base64
    return base64.urlsafe_b64encode(json.dumps(payload).encode()).decode()


def _decode_token(token: str):
    try:
        if JWT_AVAILABLE:
            payload = pyjwt.decode(token, SECRET_KEY, algorithms=["HS256"])
        else:
            import base64
            payload = json.loads(base64.urlsafe_b64decode(token.encode()).decode())
        if payload["exp"] < datetime.utcnow().timestamp():
            return None
        return payload["sub"]
    except Exception:
        return None


def require_auth(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return jsonify({"error": "Missing or invalid token"}), 401

        email = _decode_token(auth_header[7:])
        if not email:
            return jsonify({"error": "Invalid or expired token"}), 401

        conn = get_db()
        user = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        conn.close()

        if not user:
            return jsonify({"error": "User not found"}), 401

        return f(*args, user=dict(user), **kwargs)
    return decorated


def _validate_email(email: str) -> bool:
    return bool(re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email))


# Routes
@app.route("/api/register", methods=["POST"])
def register():
    data = request.get_json(silent=True) or {}
    name = str(data.get("name", "")).strip()
    email = str(data.get("email", "")).strip().lower()
    password = str(data.get("password", ""))

    if not name:
        return jsonify({"error": "Name is required"}), 400
    if not _validate_email(email):
        return jsonify({"error": "Invalid email"}), 400
    if len(password) < 6:
        return jsonify({"error": "Password too short"}), 400

    conn = get_db()
    existing = conn.execute("SELECT email FROM users WHERE email = ?", (email,)).fetchone()
    if existing:
        conn.close()
        return jsonify({"error": "Email already registered"}), 409

    user = {
        "id": str(uuid.uuid4()),
        "name": name,
        "email": email,
        "pw_hash": _hash_password(password),
        "created_at": datetime.utcnow().isoformat(),
    }

    conn.execute(
        "INSERT INTO users (id, name, email, pw_hash, created_at) VALUES (?, ?, ?, ?, ?)",
        (user["id"], user["name"], user["email"], user["pw_hash"], user["created_at"]),
    )
    conn.commit()
    conn.close()

    token = _create_token(email)
    return jsonify({
        "token": token,
        "user": {k: v for k, v in user.items() if k != "pw_hash"}
    }), 201


@app.route("/api/debug/users")
def debug_users():
    conn = get_db()
    users = [dict(row) for row in conn.execute("SELECT id, name, email, created_at FROM users")]
    conn.close()
    return jsonify(users)


if __name__ == "__main__":
    init_db()
    port = int(os.getenv("PORT", 5000))
    print(f"🚀 MindScan API with SQLite running on http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=True)
