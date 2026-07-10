import os
import io
import cv2
import base64
import sqlite3
import numpy as np
import tensorflow as tf
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import FastAPI, File, UploadFile, Form, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from PIL import Image
import bcrypt as _bcrypt
from jose import JWTError, jwt


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
SECRET_KEY  = "pneumo-ai-jwt-secret-key-2026-xK9pQ3"   # change in production
ALGORITHM   = "HS256"
TOKEN_EXPIRE_HOURS = 24 * 7   # 7 days

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.db")

# ─────────────────────────────────────────────────────────────────────────────
# FASTAPI APP
# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(title="Pneumonia AI API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

bearer = HTTPBearer(auto_error=False)


# ─────────────────────────────────────────────────────────────────────────────
# DATABASE SETUP  (SQLite)
# ─────────────────────────────────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            name       TEXT    NOT NULL,
            email      TEXT    NOT NULL UNIQUE,
            password   TEXT    NOT NULL,
            created_at TEXT    NOT NULL DEFAULT (datetime('now'))
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id       INTEGER NOT NULL,
            patient_name  TEXT    NOT NULL,
            result        TEXT    NOT NULL,
            severity      TEXT    NOT NULL,
            risk_level    TEXT    NOT NULL,
            confidence    REAL    NOT NULL,
            severity_score REAL   NOT NULL,
            explanation   TEXT    NOT NULL,
            timestamp     TEXT    NOT NULL DEFAULT (datetime('now')),
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ─────────────────────────────────────────────────────────────────────────────
# AUTH HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def hash_password(pw: str) -> str:
    return _bcrypt.hashpw(pw.encode(), _bcrypt.gensalt()).decode()

def verify_password(pw: str, hashed: str) -> bool:
    try:
        return _bcrypt.checkpw(pw.encode(), hashed.encode())
    except Exception:
        return False


def create_token(user_id: int, email: str) -> str:
    expire = datetime.now(timezone.utc) + timedelta(hours=TOKEN_EXPIRE_HOURS)
    return jwt.encode({"sub": str(user_id), "email": email, "exp": expire},
                      SECRET_KEY, algorithm=ALGORITHM)

def decode_token(token: str) -> dict:
    return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])

def get_current_user(creds: Optional[HTTPAuthorizationCredentials] = Depends(bearer)):
    if not creds:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        payload  = decode_token(creds.credentials)
        user_id  = int(payload["sub"])
    except (JWTError, KeyError, ValueError):
        raise HTTPException(status_code=401, detail="Invalid or expired token")

    conn = get_db()
    row  = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(status_code=401, detail="User not found")
    return dict(row)

# ─────────────────────────────────────────────────────────────────────────────
# PYDANTIC SCHEMAS
# ─────────────────────────────────────────────────────────────────────────────
class SignupRequest(BaseModel):
    name:     str
    email:    str
    password: str

class LoginRequest(BaseModel):
    email:    str
    password: str

# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────────────────────────────────────────
MODEL_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ATT_MODEL_PATH = os.path.join(MODEL_DIR, "best_attention_model.h5")
RES_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.h5")

attention_model = None
resnet_model    = None

try:
    if os.path.exists(ATT_MODEL_PATH):
        attention_model = tf.keras.models.load_model(ATT_MODEL_PATH)
        print(f"Attention model loaded.")
    if os.path.exists(RES_MODEL_PATH):
        resnet_model = tf.keras.models.load_model(RES_MODEL_PATH)
        print(f"ResNet model loaded.")
except Exception as e:
    print(f"Model load error: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# AI HELPERS
# ─────────────────────────────────────────────────────────────────────────────
NORMAL_THRESHOLD = 50.0
EARLY_THRESHOLD  = 75.0

def get_lung_mask(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)
    blur = cv2.GaussianBlur(gray, (7,7), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((7,7), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(gray)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:2]
    for cnt in contours:
        if cv2.contourArea(cnt) > 5000:
            cv2.drawContours(mask, [cnt], -1, 255, -1)
    mask = cv2.GaussianBlur(mask, (31,31), 0)
    return mask

def make_gradcam_heatmap(img_array, model, last_conv_layer="conv5_block3_out"):
    grad_model = tf.keras.models.Model(
        model.inputs,
        [model.get_layer(last_conv_layer).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        class_idx = tf.argmax(predictions[0])
        loss = predictions[:, class_idx]
    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    if max_val != 0:
        heatmap = heatmap / (max_val + 1e-8)
    return heatmap.numpy()

def classify_severity(pneumonia_prob):
    if pneumonia_prob < NORMAL_THRESHOLD:
        return "NORMAL", "normal", "Low Risk"
    elif pneumonia_prob < EARLY_THRESHOLD:
        return "SUSPECTED PNEUMONIA", "early", "Medium Risk"
    else:
        return "ADVANCED PNEUMONIA", "advanced", "High Risk"

def get_explanation(severity_key, confidence):
    if severity_key == "normal":
        return "No significant pneumonia patterns detected in lung regions. Radiograph appears within normal limits."
    elif severity_key == "early":
        return ("Subtle opacity detected in lung periphery suggesting possible very early-stage changes. Monitoring is recommended."
                if confidence < 60 else
                "Faint localized opacity detected indicating possible early-stage pneumonia. Clinical correlation is advised.")
    else:
        return "Dense opacity regions detected suggesting advanced pneumonia involvement. Immediate clinical evaluation is strongly recommended."

def build_gradcam_overlay(original_bgr, img_array, model, lung_mask_normalized, severity_key, w, h):
    raw_heatmap = make_gradcam_heatmap(img_array, model)
    raw_heatmap = cv2.resize(raw_heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
    if raw_heatmap.max() <= 0:
        return original_bgr.copy(), 0.0

    blur_sigma = max(w, h) * 0.025
    raw_heatmap = cv2.GaussianBlur(raw_heatmap, (0,0), sigmaX=blur_sigma, sigmaY=blur_sigma)

    soft_mask = lung_mask_normalized * 0.75 + 0.25
    raw_heatmap = raw_heatmap * soft_mask

    hmin, hmax = raw_heatmap.min(), raw_heatmap.max()
    if hmax > hmin:
        raw_heatmap = (raw_heatmap - hmin) / (hmax - hmin + 1e-8)
    else:
        return original_bgr.copy(), 0.0

    power = 1.4 if severity_key == "early" else 1.8
    focused = np.power(raw_heatmap, power)
    fmax = focused.max()
    if fmax > 0:
        focused = focused / fmax

    flat      = focused.flatten()
    top5      = np.percentile(flat[flat > 0], 95) if np.any(flat > 0) else 0.0
    gradcam_i = float(np.clip(top5, 0, 1))

    jet_bgr   = cv2.applyColorMap(np.uint8(255 * focused), cv2.COLORMAP_JET)
    alpha_val = 0.40
    blended   = (original_bgr.astype(np.float32) * (1 - alpha_val) +
                 jet_bgr.astype(np.float32) * alpha_val)
    return np.clip(blended, 0, 255).astype(np.uint8), gradcam_i

# ─────────────────────────────────────────────────────────────────────────────
# AUTH ENDPOINTS
# ─────────────────────────────────────────────────────────────────────────────
@app.post("/signup")
def signup(body: SignupRequest):
    conn = get_db()
    existing = conn.execute("SELECT id FROM users WHERE email=?", (body.email,)).fetchone()
    if existing:
        conn.close()
        raise HTTPException(status_code=400, detail="Email already registered")
    hashed = hash_password(body.password)
    conn.execute("INSERT INTO users (name, email, password) VALUES (?,?,?)",
                 (body.name.strip(), body.email.lower().strip(), hashed))
    conn.commit()
    user_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.close()
    token = create_token(user_id, body.email)
    return {"token": token, "name": body.name.strip(), "email": body.email.lower().strip()}

@app.post("/login")
def login(body: LoginRequest):
    conn = get_db()
    row  = conn.execute("SELECT * FROM users WHERE email=?", (body.email.lower().strip(),)).fetchone()
    conn.close()
    if not row or not verify_password(body.password, row["password"]):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    token = create_token(row["id"], row["email"])
    return {"token": token, "name": row["name"], "email": row["email"]}

@app.get("/me")
def me(user=Depends(get_current_user)):
    return {"id": user["id"], "name": user["name"], "email": user["email"]}

# ─────────────────────────────────────────────────────────────────────────────
# ANALYSIS ENDPOINT  (protected)
# ─────────────────────────────────────────────────────────────────────────────
@app.post("/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    patient_name: str = Form("Unknown"),
    user=Depends(get_current_user)
):
    contents    = await file.read()
    img_pil     = Image.open(io.BytesIO(contents)).convert("RGB")
    original_np = np.array(img_pil)
    original_bgr = cv2.cvtColor(original_np, cv2.COLOR_RGB2BGR)
    h, w         = original_np.shape[:2]

    img_resized    = img_pil.resize((224, 224))
    img_resized_np = np.array(img_resized)
    gray_resized   = cv2.cvtColor(img_resized_np, cv2.COLOR_RGB2GRAY)
    clahe          = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced       = clahe.apply(gray_resized)
    enhanced       = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
    img_array      = np.expand_dims(enhanced / 255.0, axis=0)

    if attention_model is None:
        raise HTTPException(status_code=503, detail="Models not loaded")

    att_preds = attention_model.predict(img_array, verbose=0)
    att_pneu  = float(att_preds[0][1]) * 100 if att_preds.shape[-1] > 1 else float(att_preds[0][0]) * 100

    res_pneu = 0.0
    if resnet_model is not None:
        res_preds = resnet_model.predict(img_array, verbose=0)
        res_pneu  = float(res_preds[0][1]) * 100 if res_preds.shape[-1] > 1 else float(res_preds[0][0]) * 100

    pneumonia_prob = max(att_pneu, res_pneu)
    normal_prob    = 100.0 - pneumonia_prob
    result_label, severity_key, risk_level = classify_severity(pneumonia_prob)
    model_confidence = pneumonia_prob if severity_key != "normal" else normal_prob

    lung_mask       = get_lung_mask(original_bgr)
    _, lung_thresh  = cv2.threshold(lung_mask, 127, 255, cv2.THRESH_BINARY)
    lung_norm       = lung_thresh.astype(np.float32) / 255.0

    overlay_bgr, gradcam_i = original_bgr.copy(), 0.0
    if severity_key in ("early", "advanced"):
        overlay_bgr, gradcam_i = build_gradcam_overlay(
            original_bgr, img_array, attention_model, lung_norm, severity_key, w, h)

    severity_score = round((model_confidence + gradcam_i * 100) / 2, 2)
    explanation    = get_explanation(severity_key, model_confidence)

    _, orig_png    = cv2.imencode(".png", original_bgr)
    _, overlay_png = cv2.imencode(".png", overlay_bgr)
    _, mask_png    = cv2.imencode(".png", lung_thresh)

    # Save to history DB
    conn = get_db()
    conn.execute("""
        INSERT INTO history
        (user_id, patient_name, result, severity, risk_level, confidence, severity_score, explanation)
        VALUES (?,?,?,?,?,?,?,?)
    """, (user["id"], patient_name, result_label, severity_key,
          risk_level, round(model_confidence, 2), severity_score, explanation))
    conn.commit()
    conn.close()

    return {
        "status":                  "success",
        "result":                  result_label,
        "severity":                severity_key,
        "risk_level":              risk_level,
        "confidence":              round(model_confidence, 2),
        "normal_prob":             round(normal_prob, 2),
        "pneumonia_prob":          round(pneumonia_prob, 2),
        "severity_score":          severity_score,
        "explanation":             explanation,
        "original_image":          f"data:image/png;base64,{base64.b64encode(orig_png).decode()}",
        "lung_segmentation_image": f"data:image/png;base64,{base64.b64encode(mask_png).decode()}",
        "gradcam_image":           f"data:image/png;base64,{base64.b64encode(overlay_png).decode()}",
    }

# ─────────────────────────────────────────────────────────────────────────────
# HISTORY ENDPOINT  (protected)
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/history")
def get_history(user=Depends(get_current_user)):
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM history WHERE user_id=? ORDER BY timestamp DESC",
        (user["id"],)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]

@app.delete("/history/{item_id}")
def delete_history(item_id: int, user=Depends(get_current_user)):
    conn = get_db()
    # verify ownership
    row = conn.execute("SELECT * FROM history WHERE id=? AND user_id=?", (item_id, user["id"])).fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Analysis record not found")
    
    conn.execute("DELETE FROM history WHERE id=?", (item_id,))
    conn.commit()
    conn.close()
    return {"status": "success", "message": "Record deleted"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
