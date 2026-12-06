# Cargo Verification & Visual Identification

## चलाने के स्टेप
1. Python 3.9+ install करें।
2. फोल्डर में जाएँ और virtual env बनाएँ:
   ```
   python -m venv venv
   venv\Scripts\activate        (Windows)
   source venv/bin/activate     (Linux/Mac)
   ```
3. `pip install -r requirements.txt`
4. `streamlit run app.py` (ब्राउज़र में http://localhost:8501 खुलेगा)

## इस्तेमाल
1. **Master Registration** टैब: Cargo ID डालें → Master फोटो upload करें या webcam से लें → Save। (एक cargo की 2-5 अलग-अलग angle की फोटो रखें तो accuracy बेहतर होती है।)
   QR values खाली छोड़ें तो Cargo ID ही QR की वैल्यू मानी जाएगी।
2. **Verify Cargo** टैब: QR (manual / webcam / image) → कार्गो की फोटो (webcam / upload / RTSP) → Verify।
   - QR रजिस्टर्ड नहीं → **NOT OK**
   - QR का cargo == फोटो से पहचाना cargo और similarity ≥ threshold → **OK** (हरा)
   - वरना **NOT OK** (लाल) + कारण
3. **Logs** टैब: Timestamp, QR data, identified cargo, score, result, image। Data `data/` फोल्डर में सेव रहता है (`masters.json`, `logs.csv`, `masters/`, `log_images/`)।

## Threshold tune करना
Sidebar का slider (default 0.45)। अपनी असली कार्गो की सही/गलत फोटो से टेस्ट करें और ऐसा मान चुनें जिस पर सही फोटो पास हो और दूसरी चीज़ें fail हों।

## Matching कैसे काम करता है
`similarity()` = 0.7 × ORB feature matching (RANSAC inliers) + 0.3 × HSV colour histogram। यह बिना भारी setup के चलता है। टेक्सचर/लेबल वाली चीज़ों पर अच्छा है; एक जैसे plain डिब्बों पर कमज़ोर हो सकता है।

## AI/Embedding पर upgrade
`app.py` में सिर्फ `similarity(query, master)` बदलें, जैसे CLIP / DINOv2 / ResNet से embedding निकालकर cosine similarity (0..1) लौटाएँ। बाकी कोड वैसा ही रहेगा। Masters के embeddings पहले से cache करने से तेज़ होगा।

## असली Industrial / IP कैमरा जोड़ना
- `app.py` में `grab_rtsp_frame(url)` फंक्शन ही कैमरा source है। IP कैमरा: Verify टैब → "IP / RTSP camera" में URL डालें (जैसे `rtsp://user:pass@192.168.1.10:554/stream1`)।
- Keyence/Cognex जैसे कैमरे: उनका SDK / TCP / FTP / shared-folder इमेज इसी फंक्शन के अंदर पढ़ें और BGR numpy image return करें। बाकी लॉजिक नहीं बदलेगा।
- Trigger-based (auto) capture चाहिए तो Verify बटन की जगह PLC/sensor signal से `verify()` + `write_log()` call करें।
- QR scanner hardware (keyboard-wedge) हो तो वह "Manual text" बॉक्स में सीधे टाइप कर देगा।
