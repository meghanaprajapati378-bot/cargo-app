"""
Cargo Verification & Visual Identification  (Streamlit)

Flow:
  1. Master Registration  -> Cargo ID + QR values + master images (data/masters/, data/masters.json)
  2. QR Verification      -> QR valid/registered? -> Cargo ID
  3. Camera Capture       -> photo (webcam / upload / IP-RTSP camera)
  4. Comparison           -> QR cargo == visually identified cargo and score >= threshold -> OK else NOT OK
  5. Logs                 -> data/logs.csv + data/log_images/

Run:  streamlit run app.py
"""
import csv
import json
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------
# Paths / storage
# --------------------------------------------------------------------------
BASE = Path(__file__).parent / "data"
MASTER_DIR = BASE / "masters"
LOG_IMG_DIR = BASE / "log_images"
MASTERS_JSON = BASE / "masters.json"
LOG_CSV = BASE / "logs.csv"
LOG_FIELDS = ["timestamp", "qr_data", "qr_cargo_id", "identified_cargo",
              "similarity", "result", "reason", "image"]

for d in (MASTER_DIR, LOG_IMG_DIR):
    d.mkdir(parents=True, exist_ok=True)


def load_db() -> dict:
    if MASTERS_JSON.exists():
        return json.loads(MASTERS_JSON.read_text(encoding="utf-8"))
    return {}


def save_db(db: dict) -> None:
    MASTERS_JSON.write_text(json.dumps(db, indent=2, ensure_ascii=False), encoding="utf-8")


def safe_id(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", text.strip())


def bytes_to_bgr(data: bytes):
    arr = np.frombuffer(data, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def save_bgr(path: Path, img) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


# --------------------------------------------------------------------------
# QR reading  (OpenCV built-in; pyzbar is used too if installed)
# --------------------------------------------------------------------------
def decode_qr(img) -> str:
    if img is None:
        return ""
    candidates = [img, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)]
    h, w = img.shape[:2]
    if max(h, w) < 1000:
        candidates.append(cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
    detector = cv2.QRCodeDetector()
    for c in candidates:
        try:
            text, _, _ = detector.detectAndDecode(c)
        except cv2.error:
            text = ""
        if text:
            return text
    try:  # optional, more robust reader
        from pyzbar.pyzbar import decode as zbar_decode
        for c in candidates:
            res = zbar_decode(c)
            if res:
                return res[0].data.decode("utf-8", errors="ignore")
    except Exception:
        pass
    return ""


def resolve_qr(db: dict, qr: str):
    """QR value -> Cargo ID (None if not registered)."""
    qr = qr.strip()
    for cid, info in db.items():
        if qr == cid or qr in info.get("qr_values", []):
            return cid
    return None


# --------------------------------------------------------------------------
# Visual matching  (no heavy setup: ORB features + colour histogram)
# To upgrade to an AI/embedding model, replace similarity() only.
# --------------------------------------------------------------------------
def _prep(img, max_side=640):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


def orb_score(a, b) -> float:
    orb = cv2.ORB_create(1500)
    ka, da = orb.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None)
    kb, db_ = orb.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)
    if da is None or db_ is None or len(ka) < 8 or len(kb) < 8:
        return 0.0
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db_, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 8:
        return len(good) / 80.0
    src = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if H is None or mask is None:
        return 0.0
    return float(min(1.0, int(mask.sum()) / 40.0))


def hist_score(a, b) -> float:
    def h(img):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
        return cv2.normalize(hist, hist).flatten()
    return float(max(0.0, cv2.compareHist(h(a), h(b), cv2.HISTCMP_CORREL)))


def similarity(query, master) -> float:
    """0..1 similarity. Replace this function with an embedding model later."""
    q, m = _prep(query), _prep(master)
    return round(0.7 * orb_score(q, m) + 0.3 * hist_score(q, m), 4)


# --------------------------------------------------------------------------
# Camera source abstraction  (change here for IP / RTSP / industrial camera)
# --------------------------------------------------------------------------
def grab_rtsp_frame(url: str):
    """Read one frame from an IP camera / RTSP stream.
    For Keyence / Cognex etc.: replace this body with the vendor SDK / TCP / FTP call
    and just return a BGR numpy image."""
    cap = cv2.VideoCapture(url)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------
def verify(qr_value: str, cargo_img, db: dict, threshold: float) -> dict:
    res = {"qr": qr_value.strip(), "cargo_id": "", "best_id": "", "score": 0.0,
           "result": "NOT OK", "reason": "", "per_cargo": {}, "best_master": None}
    if not res["qr"]:
        res["reason"] = "QR कोड खाली है / पढ़ा नहीं जा सका।"
        return res
    cid = resolve_qr(db, res["qr"])
    if cid is None:
        res["reason"] = f"QR '{res['qr']}' सिस्टम में रजिस्टर्ड नहीं है (अमान्य QR)।"
        return res
    res["cargo_id"] = cid
    if not db[cid].get("images"):
        res["reason"] = f"Cargo {cid} की कोई Master Image सेव नहीं है।"
        return res
    if cargo_img is None:
        res["reason"] = "कार्गो की फोटो नहीं मिली।"
        return res

    best_img_path = {}
    for c, info in db.items():
        for rel in info.get("images", []):
            m = cv2.imread(str(BASE / rel))
            if m is None:
                continue
            s = similarity(cargo_img, m)
            if s > res["per_cargo"].get(c, -1):
                res["per_cargo"][c] = s
                best_img_path[c] = BASE / rel

    if not res["per_cargo"]:
        res["reason"] = "Master Images पढ़ी नहीं जा सकीं।"
        return res
    best = max(res["per_cargo"], key=res["per_cargo"].get)
    res["best_id"] = best
    res["score"] = res["per_cargo"].get(cid, 0.0)
    res["best_master"] = best_img_path.get(cid)

    if best == cid and res["score"] >= threshold:
        res["result"] = "OK"
        res["reason"] = "QR और फोटो दोनों एक ही Cargo से मैच करते हैं।"
    elif best != cid and res["per_cargo"][best] >= threshold:
        res["reason"] = (f"फोटो Cargo '{best}' (score {res['per_cargo'][best]:.2f}) जैसी है, "
                         f"जबकि QR Cargo '{cid}' का है।")
    else:
        res["reason"] = (f"फोटो Cargo '{cid}' की Master Image से मैच नहीं हुई "
                         f"(similarity {res['score']:.2f} < threshold {threshold:.2f}) - अनजान/दूसरा आइटम हो सकता है।")
    return res


def write_log(res: dict, img) -> None:
    ts = datetime.now()
    img_rel = ""
    if img is not None:
        name = f"{ts:%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}.jpg"
        save_bgr(LOG_IMG_DIR / name, img)
        img_rel = f"log_images/{name}"
    new = not LOG_CSV.exists()
    with LOG_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow({
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "qr_data": res["qr"], "qr_cargo_id": res["cargo_id"],
            "identified_cargo": res["best_id"], "similarity": res["score"],
            "result": res["result"], "reason": res["reason"], "image": img_rel,
        })


def show_result(res: dict) -> None:
    ok = res["result"] == "OK"
    color, bg = ("#0a7d2c", "#d9f7e3") if ok else ("#b00020", "#fde0e4")
    st.markdown(
        f"<div style='background:{bg};border:4px solid {color};border-radius:16px;"
        f"padding:24px;text-align:center'>"
        f"<div style='font-size:72px;font-weight:800;color:{color}'>{res['result']}</div>"
        f"<div style='font-size:18px;color:{color}'>{res['reason']}</div></div>",
        unsafe_allow_html=True)


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
st.set_page_config(page_title="Cargo Verification", page_icon="📦", layout="wide")
st.title("📦 Cargo Verification & Visual Identification")

db = load_db()
with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Similarity threshold", 0.1, 0.95, 0.45, 0.05,
                          help="इससे ऊपर का score = मैच। अपनी असली इमेजेस पर टेस्ट करके सेट करें।")
    st.caption(f"Registered cargos: {len(db)}")

tab_verify, tab_reg, tab_logs = st.tabs(["✅ Verify Cargo", "🗂️ Master Registration", "📜 Logs"])

# ---------------------------- Verify tab ----------------------------------
with tab_verify:
    c1, c2 = st.columns(2)
    qr_value = ""
    with c1:
        st.subheader("Step 1 — QR Scan")
        mode = st.radio("QR input", ["Manual text", "Webcam", "Image upload"], horizontal=True)
        if mode == "Manual text":
            qr_value = st.text_input("QR text / Cargo ID")
        else:
            shot = (st.camera_input("QR दिखाकर फोटो लें", key="qr_cam") if mode == "Webcam"
                    else st.file_uploader("QR image", type=["png", "jpg", "jpeg"], key="qr_up"))
            if shot is not None:
                qr_value = decode_qr(bytes_to_bgr(shot.getvalue()))
                st.success(f"QR: {qr_value}") if qr_value else st.error("QR पढ़ा नहीं जा सका")
    cargo_img = None
    with c2:
        st.subheader("Step 2 — Cargo Photo")
        src = st.radio("Photo source", ["Webcam", "Upload", "IP / RTSP camera"], horizontal=True)
        if src == "Webcam":
            shot = st.camera_input("कार्गो की फोटो", key="cargo_cam")
            if shot is not None:
                cargo_img = bytes_to_bgr(shot.getvalue())
        elif src == "Upload":
            shot = st.file_uploader("Cargo image", type=["png", "jpg", "jpeg"], key="cargo_up")
            if shot is not None:
                cargo_img = bytes_to_bgr(shot.getvalue())
                st.image(cargo_img, channels="BGR", use_container_width=True)
        else:
            url = st.text_input("RTSP URL", placeholder="rtsp://user:pass@192.168.1.10:554/stream1")
            if st.button("Grab frame") and url:
                st.session_state["rtsp_frame"] = grab_rtsp_frame(url)
            cargo_img = st.session_state.get("rtsp_frame")
            if cargo_img is not None:
                st.image(cargo_img, channels="BGR", use_container_width=True)
            elif url:
                st.warning("Frame नहीं मिला")

    st.divider()
    if st.button("🔍 Verify", type="primary", use_container_width=True):
        res = verify(qr_value, cargo_img, db, threshold)
        write_log(res, cargo_img)
        show_result(res)
        if res["per_cargo"]:
            a, b = st.columns(2)
            if cargo_img is not None:
                a.image(cargo_img, channels="BGR", caption="Captured", use_container_width=True)
            if res["best_master"]:
                b.image(str(res["best_master"]), caption=f"Master of {res['cargo_id']} (score {res['score']:.2f})",
                        use_container_width=True)
            st.write("Similarity per cargo:")
            st.dataframe(pd.DataFrame(sorted(res["per_cargo"].items(), key=lambda x: -x[1]),
                                      columns=["Cargo ID", "Best similarity"]), hide_index=True)

# ------------------------- Registration tab -------------------------------
with tab_reg:
    st.subheader("नई / मौजूदा Cargo की Master Image जोड़ें")
    cid_in = st.text_input("Cargo ID / SKU")
    label = st.text_input("Expected label / type (optional)")
    qr_extra = st.text_input("QR values (comma separated; खाली छोड़ें तो Cargo ID ही QR माना जाएगा)")
    ups = st.file_uploader("Master images upload करें", type=["png", "jpg", "jpeg"],
                           accept_multiple_files=True, key="reg_up")
    cam = st.camera_input("या कैमरे से Master फोटो लें", key="reg_cam")
    if st.button("💾 Save Master", type="primary"):
        cid = safe_id(cid_in)
        files = [u.getvalue() for u in ups] + ([cam.getvalue()] if cam is not None else [])
        if not cid:
            st.error("Cargo ID डालें")
        elif not files and cid not in db:
            st.error("कम से कम एक image दें")
        else:
            info = db.setdefault(cid, {"label": "", "qr_values": [], "images": []})
            if label:
                info["label"] = label
            qrs = [q.strip() for q in qr_extra.split(",") if q.strip()] or [cid_in.strip()]
            for q in qrs:
                if q and q not in info["qr_values"]:
                    info["qr_values"].append(q)
            for data in files:
                img = bytes_to_bgr(data)
                if img is None:
                    continue
                name = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}.jpg"
                save_bgr(MASTER_DIR / cid / name, img)
                info["images"].append(f"masters/{cid}/{name}")
            save_db(db)
            st.success(f"Saved: {cid} ({len(info['images'])} master images)")
            st.rerun()

    st.divider()
    st.subheader("Registered Cargos")
    if not db:
        st.info("अभी कोई Cargo रजिस्टर्ड नहीं है।")
    for cid, info in list(db.items()):
        with st.expander(f"{cid} — {info.get('label') or 'no label'}  ({len(info['images'])} images)"):
            st.write("QR values:", ", ".join(info["qr_values"]))
            cols = st.columns(4)
            for i, rel in enumerate(info["images"]):
                if (BASE / rel).exists():
                    cols[i % 4].image(str(BASE / rel), use_container_width=True)
            if st.button(f"🗑️ Delete {cid}", key=f"del_{cid}"):
                shutil.rmtree(MASTER_DIR / cid, ignore_errors=True)
                db.pop(cid)
                save_db(db)
                st.rerun()

# ------------------------------ Logs tab ----------------------------------
with tab_logs:
    st.subheader("Verification History")
    if LOG_CSV.exists():
        df = pd.read_csv(LOG_CSV).iloc[::-1].reset_index(drop=True)
        st.dataframe(df, use_container_width=True)
        st.download_button("⬇️ Download CSV", LOG_CSV.read_bytes(), "logs.csv", "text/csv")
        idx = st.number_input("Row number देखने के लिए (0 = latest)", 0, max(len(df) - 1, 0), 0)
        img_rel = df.loc[idx, "image"]
        if isinstance(img_rel, str) and img_rel and (BASE / img_rel).exists():
            st.image(str(BASE / img_rel), caption=f"{df.loc[idx, 'timestamp']} — {df.loc[idx, 'result']}", width=400)
    else:
        st.info("अभी कोई log नहीं है।")
