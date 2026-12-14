import os
# --- GPU (Apple Silicon / arm64) compatibility patches ---
# Patch 1: บังคับ Legacy Keras (Keras 2) + กัน OpenMP ชนกัน — ต้องตั้งก่อน import tensorflow/torch
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import time
import uuid
import json
import sqlite3
import threading
import queue
from datetime import datetime, date
from pathlib import Path
from io import BytesIO

## Web & Utility Libraries
from flask import Flask, request, jsonify, send_from_directory
import requests
from PIL import Image
import cv2
import numpy as np

## AI & Data Science Libraries (YOLO crop)
import torch

# torch.load patch: PyTorch 2.6+ เปลี่ยนดีฟอลต์ weights_only เป็น True ทำให้
# โหลดไฟล์ .pt เก่า (เช่น YOLOv5 checkpoint) ไม่ผ่าน — ปลอดภัยเพราะไฟล์โมเดล
# มาจากเซิร์ฟเวอร์ของทีมเราเอง ไม่ใช่แหล่งภายนอก (แพตช์เดียวกับที่ใช้ใน
# best-frame API)
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

## Model Libraries
# Patch 2: import sklearn ก่อน tensorflow เสมอ กัน numpy ABI conflict ตอนใช้ RF pickle
import sklearn
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image as KImage
from efficientnet.tfkeras import preprocess_input
import pickle

#################### 🌷 Initialization & Setup 🌷 ####################

APP_ROOT = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR = os.path.join(APP_ROOT, 'static', 'images')
DB_PATH = os.path.join(APP_ROOT, 'local_database.db')

os.makedirs(IMAGE_DIR, exist_ok=True)

app = Flask(__name__)
task_queue = queue.Queue()

#################### 🌷 Database Management (SQLite) 🌷 ####################

def get_db():
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS tokens (
                user_id TEXT,
                token_id TEXT PRIMARY KEY,
                expiration_time TEXT,
                permissions TEXT
            )
        ''')
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS requests_log (
                uuid TEXT PRIMARY KEY,
                date TEXT,
                user_id TEXT,
                token_id TEXT,
                img_url TEXT,
                status TEXT
            )
        ''')
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS tasks (
                uuid TEXT PRIMARY KEY,
                user_id TEXT,
                token_id TEXT,
                status TEXT,
                result_json TEXT,
                created_at TEXT,
                updated_at TEXT
            )
        ''')
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                uuid TEXT,
                row_key TEXT,
                hid TEXT,
                did TEXT,
                pid TEXT,
                user_id TEXT,
                token_id TEXT,
                date TEXT,
                path_ui TEXT,
                GC_fname TEXT,
                O_fname TEXT,
                FP_predict TEXT,
                FP TEXT,
                top1 TEXT,
                top3_1 TEXT,
                top3_2 TEXT,
                top3_3 TEXT
            )
        ''')
        conn.commit()

init_db()

#################### 🌷 Models loading 🌷 ####################

print("📦 Loading Classification Models...")
model0 = load_model('./model/modelEffNetB5_ML-unlearn_unfreezeB4-B7-R2.h5')
effb5 = model0.get_layer('efficientnet-b5')
target_layer = effb5.get_layer('top_conv') 

with open('./model/modelrf_EffNet5_b5_1FC_cross_15AB_15AB.pkl', 'rb') as file:
    RF15AB = pickle.load(file)

modelFP = load_model('./model/B5R2b5_5FP_1FC_Full_1.h5')
print("✅ Classification Models loaded successfully!")

# --- YOLOv5 สำหรับ crop รูปก่อนส่งเข้าโมเดลจำแนกโรค ---
# TODO: แก้ 2 path นี้ให้ตรงกับเครื่องจริง — ควรเป็นไฟล์เดียวกับที่ใช้ใน
# best-frame API (Config.BASE_DIR + 'models/yolov5' และ Config.YOLO_MODEL_PATH)
YOLO_REPO_DIR = "./yolov5"
YOLO_MODEL_PATH = "./model/Modelyolo5_FanDetect.pt"
YOLO_DEVICE = "cpu"  # เปลี่ยนเป็น "cuda" ถ้าเครื่องมี GPU

print("📦 Loading YOLOv5 Model (สำหรับ crop ก่อน inference)...")
yolo_model = torch.hub.load(YOLO_REPO_DIR, 'custom', path=YOLO_MODEL_PATH, source='local')
yolo_model.to(YOLO_DEVICE)

# threshold เดียวกับที่เคยใช้ใน production จริง (appserv-2025-2.py เวอร์ชัน Azure) —
# ตั้งครั้งเดียวตรงนี้พอ ไม่ต้องตั้งใหม่ทุกครั้งที่เรียกเหมือนโค้ดเดิม เพราะ
# โมเดลตัวนี้ถูกโหลดไว้ใช้ซ้ำอยู่แล้ว
yolo_model.conf = 0.50  # NMS confidence threshold
yolo_model.iou = 0.50   # NMS IoU threshold

print("✅ YOLOv5 Loaded Successfully!")

#################### 🌷 Global Configs & Parameters 🌷 ####################

ABnormalities = ['AB01: Mild Fatty Liver', 'AB02: Moderate Fatty Liver', 'AB03: Severe Fatty Liver', 
                 'AB04: Cirrhosis', 'AB05: PDF level 1', 'AB06: PDF level 2', 'AB07: PDF level 3', 'AB081: Liver Mass',
                 'AB082: Bile Duct Dilatation - IHD stone', 'AB083: Liver Mass and Bile Duct Dilatation', 
                 'AB09: Gallbladder Stone','AB10: Gallbladder-Mass,Polyp,Sludg', 'AB11: Renal Abnormalities - Hydronephrosis',
                 'AB12: Splenomegaly - Spleen Abnormalities','Normal']

# ── Prior per-view (16 มุม × 15 คลาส) — แทนของเดิมที่เป็น per-group 5×15 (6 ก.ย. 69) ──
# เดิม prior มี 5 แถว (FPA-FPE) แล้วจับหลายมุมยัดลงกลุ่มเดียวกัน ทำให้มุมที่เห็นคนละอวัยวะ
# ถูกกรองด้วยเกณฑ์เดียวกัน และ P8/P14 ตกเป็น FPE = ไม่กรองอะไรเลย (เคยทำให้ P8 ตอบ
# "Liver Mass 99.59%" จากภาพไตขวา — ดู HANDOFF.md ข้อ 12)
# ตอนนี้ทุกมุมมีแถวของตัวเอง
#
# ค่า: 1 = เป็นไปได้ที่มุมนี้ · 0.5 = เป็นไปได้แต่ลดน้ำหนัก · 0 = เป็นไปไม่ได้ ปิดสนิท
# ลำดับคอลัมน์ต้องตรงกับ ABnormalities ด้านบนเป๊ะ
VIEW_PRIOR = {
    #        AB01   AB02   AB03   AB04   AB05   AB06   AB07  AB081  AB082  AB083   AB09   AB10   AB11   AB12 Normal
    'P1':  [    1,     1,     1,     1,     1,     1,     1,     1,     1,     1,     0,     0,     0,     0,     1],
    'P2':  [    1,     1,     1,     1,     1,     1,     0,     1,     1,     0,     0,     0,     0,     0,     1],
    'P3':  [    1,     1,     1,     1,     1,     1,     1,     1,     1,     1,     0,     0,     0,     0,     1],
    'P4':  [    1,     1,     1,     1,     1,     1,     1,     1,     1,     1,   0.5,     0,     0,     0,     1],
    'P5':  [    1,     1,     1,     1,     1,     0,   0.5,     1,     1,     1,     0,     0,     0,     0,     1],
    'P6':  [    1,     1,     1,     1,     1,     0,     1,     1,     1,     1,   0.5,     0,     0,     0,     1],
    'P7':  [    1,   0.5,   0.5,   0.5,     0,     0,     0,     1,     1,   0.5,     0,     0,     1,     0,     1],
    'P8':  [    1,   0.5,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     1,     0,     1],
    'P9':  [    0,     0,     0,     0,   0.5,     0,     0,     0,     0,     0,     0,     0,     0,     0,     1],
    'P10': [    0,     0,     0,     1,     0,     0,     0,     0,     0,     0,     0,     0,     1,     1,     1],
    'P11': [    0,     0,     0,     1,     0,     0,     0,     0,     0,     0,     0,     0,   0.5,     1,     1],
    'P12': [    0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     1,     0,     1],
    'P13': [    0,     0,     0,     0,     0,     0,     0,   0.5,     1,     0,     1,     1,     0,     0,     1],
    'P14': [    0,     0,     0,     0,     0,     0,     0,   0.5,     0,     0,     1,     1,     0,     0,     1],
    'P15': [    0,     0,     0,     0,     0,     0,     0,   0.5,     1,     0,     0,     0,     0,     0,     1],
    'P16': [    0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     1],
}
# ⚠️ P10 (ม้าม+ไตซ้าย) และ P13 (ถุงน้ำดี+CBD) ไม่มีอยู่ในตารางต้นฉบับที่ได้รับมา (มีแค่ 14 มุม)
#    ทั้งสองเป็นมุมที่เห็น "สองอวัยวะพร้อมกัน" จึงกำหนดเป็น union (element-wise max) ของ
#    มุมเดี่ยวที่ประกอบกัน: P10 = max(P11 ม้าม, P12 ไตซ้าย) · P13 = max(P14 ถุงน้ำดี, P15 CBD)
#    เลือกทาง union เพราะการปิดคลาสที่ "มองเห็นได้จริงในภาพ" อันตรายกว่าการปล่อยผ่าน
#    🔴 ยังไม่ได้ยืนยันกับทีมเจ้าของโมเดล — ถ้าได้ค่าจริงมาแล้วให้แทนที่ 2 แถวนี้
#
# ⚠️ ต้นฉบับมี AB04 × P11 = 3 ซึ่งจะ "ขยาย" ความน่าจะเป็น 3 เท่า (ทุกช่องอื่นเป็น 0/0.5/1)
#    ยืนยันแล้วว่าพิมพ์ผิด แก้เป็น 1

_PRIOR_NO_FILTER = [1] * 15     # ไม่ส่งมุมมา / มุมที่ไม่รู้จัก -> ไม่กรอง (พฤติกรรมเดิมของ v2/v3)

position_group = ['FPA', 'FPB', 'FPC', 'FPD', 'FPE']

# กลุ่ม FP ยังใช้อยู่ 2 ที่ (ไม่เกี่ยวกับการกรองแล้ว):
#   1) field `FP` ใน payload — ฝั่งเว็บเก็บเป็น `fp_group` ไว้ย้อนสอบ
#   2) `FP_predict` = กลุ่มที่ modelFP ทำนายเอง (คนละเรื่องกับ prior)
VIEW_TO_FP = {
    'P1': 'FPA', 'P2': 'FPA',
    'P3': 'FPB', 'P4': 'FPB', 'P5': 'FPB', 'P9': 'FPB',
    'P6': 'FPC', 'P7': 'FPC', 'P13': 'FPC', 'P15': 'FPC',
    'P10': 'FPD', 'P11': 'FPD', 'P12': 'FPD',
    'P8': 'FPE', 'P14': 'FPE', 'P16': 'FPE',
}
FP_FALLBACK = 'FPE'


def resolve_view_prior(view_id):
    """คืน (มุมที่ normalize แล้วหรือ None, เวกเตอร์ prior 15 ค่า, ใช้ prior จริงไหม, ชื่อกลุ่ม FP)

    มุมที่ไม่รู้จัก / ไม่ส่งมา -> ไม่กรอง (prior_applied=False) เพื่อให้ client เก่าไม่พัง
    """
    v = str(view_id or '').strip().upper()
    prior = VIEW_PRIOR.get(v)
    if prior is None:
        return (v or None), _PRIOR_NO_FILTER, False, FP_FALLBACK
    return v, prior, True, VIEW_TO_FP.get(v, FP_FALLBACK)

try:
    INPUT_SIZE = int(model0.input_shape[1]) if model0.input_shape[1] else 456
except Exception:
    INPUT_SIZE = 456

#################### 🌷 Helper Functions & Garbage Collector 🌷 ####################

# 0 หรือไม่ตั้ง = ไม่ลบเลย เก็บไฟล์ไว้ตลอด (ค่าเริ่มต้นตั้งแต่ 25 ก.ย. 69)
GC_MAX_AGE_HOURS = int(os.environ.get("BITNET_GC_MAX_AGE_HOURS", "0") or 0)


def cleanup_garbage_files(max_age_hours=720):
    """ทำความสะอาดไฟล์รูปเก่าที่เก็บไว้นานเกิน 1 เดือน (720 ชั่วโมง)"""
    try:
        now = time.time()
        cutoff = now - (max_age_hours * 3600)
        for fname in os.listdir(IMAGE_DIR):
            fpath = os.path.join(IMAGE_DIR, fname)
            if os.path.isfile(fpath) and os.path.getmtime(fpath) < cutoff:
                os.remove(fpath)
                print(f"🧹 Garbage Collected: Removed file older than 1 month -> {fname}")
    except Exception as e:
        print(f"⚠️ Error cleaning up garbage files: {e}")

def check_token_local(user_id, token_id):
    if not token_id or token_id == "bypass":
        return True, "✅ Bypass Validation", ["API-ORG-CARI"]
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM tokens WHERE token_id = ?", (token_id,))
        row = cursor.fetchone()
        if not row:
            return False, "❌ Token not found", []
        
        exp_time = datetime.fromisoformat(row['expiration_time'])
        if datetime.now() > exp_time:
            return False, "⚠️ Token expired", []
        
        perms = [p.strip() for p in row['permissions'].split(',')] if row['permissions'] else []
        return True, "✅ Token Valid", perms

def get_last_conv_layer_obj(model):
    for l in model.submodules:
        if isinstance(l, tf.keras.layers.Conv2D):
            return l
    raise ValueError("No Conv2D layer found.")

def grad_cam(img_batch, class_index, target_layer=None, out_size=None):
    if target_layer is None:
        target_layer = get_last_conv_layer_obj(effb5)
    grad_model = tf.keras.models.Model([effb5.inputs], [target_layer.output, effb5.output])
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_batch)
        loss = preds[:, class_index]
    grads = tape.gradient(loss, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2)).numpy()
    conv_out = conv_out[0].numpy()
    cam = conv_out @ pooled_grads
    cam = np.maximum(cam, 0)
    cam /= (cam.max() + 1e-8)
    # out_size = (w, h) ของภาพจริง  ถ้าไม่ส่งมาจะได้จัตุรัสเท่าขนาด input ของโมเดล
    cam = cv2.resize(cam, out_size or (INPUT_SIZE, INPUT_SIZE))
    heatmap = (255 * cam).astype(np.uint8)
    return cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

def load_and_preprocess(img_path_or_pil):
    if isinstance(img_path_or_pil, str):
        img = KImage.load_img(img_path_or_pil, target_size=(INPUT_SIZE, INPUT_SIZE))
        img = KImage.img_to_array(img)
    else:
        img = np.array(img_path_or_pil.resize((INPUT_SIZE, INPUT_SIZE)).convert('RGB'))
    x = preprocess_input(img.astype(np.float32))
    return img, np.expand_dims(x, axis=0)

def overlay_cam(orig_img_uint8, heatmap, alpha=0.35):
    base = (orig_img_uint8 * 255).astype(np.uint8) if orig_img_uint8.max() <= 1.0 else orig_img_uint8.astype(np.uint8)
    return cv2.addWeighted(heatmap, alpha, base, 1 - alpha, 0)

def grad_camft_local(safe_filename, C_class, target_layer, source_image_path=None):
    image_path = source_image_path or os.path.join(IMAGE_DIR, safe_filename + ".png")
    if not os.path.exists(image_path):
        return ""
    
    base = cv2.imread(image_path)          # BGR ขนาดจริงของภาพ (ไม่ถูกย่อ)
    if base is None:
        return ""
    h, w = base.shape[:2]

    # inference ยังใช้ 456x456 ตามที่โมเดลต้องการ — ห้ามแตะ ไม่งั้นผลทำนายเปลี่ยน
    _, x = load_and_preprocess(image_path)

    # แต่ heatmap อัปสเกลกลับไปที่ (w, h) จริง แล้วซ้อนบนภาพขนาดจริง
    # ภาพที่เซฟจึงไม่ถูกบีบ และวางทับภาพต้นฉบับในหน้าเว็บได้ตรงทีละพิกเซล
    heatmap = grad_cam(x, class_index=C_class, target_layer=target_layer, out_size=(w, h))
    overlay = overlay_cam(base, heatmap)

    save_name = safe_filename + "_GC.png"
    save_path = os.path.join(IMAGE_DIR, save_name)
    rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(save_path)

    return f"/static/images/{save_name}"

def calculate_prior(resultrf_15ab, prior_vec):
    """คูณ softmax ด้วย prior ของมุมนั้นแบบ element-wise

    ⚠️ ไม่ normalize ใหม่หลังคูณ — คงสูตรเดิมของ v1 ไว้ (ดู HANDOFF.md ข้อ 12)
    ผลคือถ้าโมเดลมั่นใจในคลาสที่ prior ปิดสนิท ค่าที่เหลือจะเกือบศูนย์ แล้วตกไปที่ Normal
    ด้วย confidence ต่ำมาก ซึ่งเป็นพฤติกรรมที่ตั้งใจ ไม่ใช่บั๊ก
    """
    return np.squeeze(resultrf_15ab) * np.asarray(prior_vec, dtype=float)

def crop_with_yolo(image_path, output_path):
    """Crop the region YOLO is most confident about, then feed that (instead
    of the full frame) to the classification model — same crop logic as the
    best-frame API, but run once per request instead of once per frame.
    Falls back to the original uncropped image if YOLO finds nothing, so a
    missed detection never fails the whole request."""
    try:
        with torch.no_grad():
            results = yolo_model([image_path])
        det = results.xyxy[0]
        if len(det) == 0:
            return image_path
        img = cv2.imread(image_path)
        if img is None:
            return image_path
        xmin, ymin, xmax, ymax, conf, cls = det[0].tolist()
        crop_img = img[int(ymin):int(ymax), int(xmin):int(xmax)]
        if crop_img.size == 0:
            return image_path
        cv2.imwrite(output_path, crop_img)
        return output_path
    except Exception as e:
        print(f"⚠️ YOLO crop failed, using full image instead: {e}")
        return image_path

#################### 2. Background Task Queue Worker 🌷 ####################

def process_batch_worker():
    MINI_BATCH_SIZE = 8
    while True:
        try:
            tasks_to_process = []
            while len(tasks_to_process) < MINI_BATCH_SIZE:
                try:
                    task = task_queue.get(timeout=1.0)
                    tasks_to_process.append(task)
                except queue.Empty:
                    break

            if not tasks_to_process:
                continue

            now_iso = datetime.now().isoformat()
            with get_db() as conn:
                cursor = conn.cursor()
                for t in tasks_to_process:
                    cursor.execute("UPDATE tasks SET status = 'processing', updated_at = ? WHERE uuid = ?", 
                                   (now_iso, t['uniqueIDP']))
                conn.commit()

            batch_tensors = []
            valid_meta = []

            for task in tasks_to_process:
                uniqueIDP = task['uniqueIDP']
                user_id = task.get('user_id', 'unknown')
                token_id = task.get('token_id', 'unknown')
                url_or_path = task.get('img_path', '')

                is_valid, msg, perms = check_token_local(user_id, token_id)
                if not is_valid:
                    with get_db() as conn:
                        conn.cursor().execute("UPDATE tasks SET status = 'failed', updated_at = ? WHERE uuid = ?", 
                                              (datetime.now().isoformat(), uniqueIDP))
                        conn.commit()
                    continue

                safe_filename = f"{uniqueIDP}_{uuid.uuid4().hex[:6]}"
                local_original_path = os.path.join(IMAGE_DIR, safe_filename + ".png")

                try:
                    if url_or_path.startswith(('http://', 'https://')):
                        resp = requests.get(url_or_path, timeout=15)
                        img = Image.open(BytesIO(resp.content))
                    else:
                        img = Image.open(url_or_path)
                    
                    img.convert('RGB').save(local_original_path)
                except Exception as e:
                    print(f"❌ Read Image Error [{uniqueIDP}]: {e}")
                    with get_db() as conn:
                        conn.cursor().execute("UPDATE tasks SET status = 'failed', updated_at = ? WHERE uuid = ?", 
                                              (datetime.now().isoformat(), uniqueIDP))
                        conn.commit()
                    continue

                # Crop ก่อนส่งเข้าโมเดล — ภาพเต็มที่เพิ่ง save ไว้ข้างบนยังคง
                # เป็น img_path ที่โชว์ให้ผู้ใช้เห็นเหมือนเดิม ส่วนภาพที่ crop
                # แล้วนี้ใช้แค่ภายในสำหรับ inference + Grad-CAM เท่านั้น
                #
                # pre_cropped=true = ผู้เรียกส่งภาพที่ crop มาแล้ว (best-frame API ทำให้ด้วย
                # กล่องสัดส่วนตายตัว) จึงข้าม YOLO ไปเลย  วัดแล้ว 1 ก.ย. 69: ทางนี้ให้ผล
                # ตรงกับการใช้ YOLO 17/18 (94%) ขณะที่ปล่อยให้ YOLO crop ซ้ำบนภาพที่ crop
                # มาแล้วได้ 16/18 (89%)  ดู HANDOFF.md ของรีโปนี้ ข้อ 4 หัวข้อ 🧫
                #
                # ⚠️ ต้องเป็นภาพที่ crop ด้วยกล่อง "frame_bitnet" เท่านั้น ถ้าส่งภาพเต็มมา
                # พร้อม pre_cropped=true จะเหลือความตรงกันแค่ 10/18 (56%)
                if bool(task.get('pre_cropped', False)):
                    model_input_path = local_original_path
                else:
                    cropped_path = os.path.join(IMAGE_DIR, safe_filename + "_crop.png")
                    model_input_path = crop_with_yolo(local_original_path, cropped_path)

                _, x = load_and_preprocess(model_input_path)
                batch_tensors.append(x)
                valid_meta.append({
                    'task': task,
                    'uniqueIDP': uniqueIDP,
                    'safe_filename': safe_filename,
                    'local_path': local_original_path,
                    'model_input_path': model_input_path,
                    'perms': perms
                })

            if not batch_tensors:
                for t in tasks_to_process:
                    task_queue.task_done()
                continue

            input_batch = np.vstack(batch_tensors)
            all_results_15ab = model0.predict(input_batch)
            all_results_fp_raw = modelFP.predict(input_batch)

            for i, meta in enumerate(valid_meta):
                res_15ab_single = all_results_15ab[i:i+1]
                res_fp_single = np.argmax(all_results_fp_raw[i])
                uniqueIDP = meta['uniqueIDP']
                task = meta['task']
                safe_filename = meta['safe_filename']

                def _summarize(vec):
                    """คืน (index คำตอบ, ข้อความ top1, list ข้อความ top3) จากเวกเตอร์ 15 คลาส"""
                    order = vec.argsort()[::-1][:3]
                    t3 = [
                        f'{vec[order[k]]*100:.2f}% : {ABnormalities[order[k]]}' if vec[order[k]] > 0.0001 else '---'
                        for k in range(3)
                    ]
                    c = int(np.argmax(vec))
                    t1 = f'Normal with probability = {vec[c]*100:.2f}%' if c == len(vec)-1 \
                         else f'{ABnormalities[order[0]]} with probability = {vec[c]*100:.2f}%'
                    return c, t1, t3

                # prior per-view: กรองด้วยแถวของมุมที่ผู้ใช้สแกนโดยตรง (6 ก.ย. 69)
                view_norm, prior_vec, prior_applied, fp_name = resolve_view_prior(task.get('view_id'))

                res_final = calculate_prior(res_15ab_single, prior_vec)   # ที่รายงานออกไปจริง
                res_raw = np.squeeze(res_15ab_single).astype(float)       # ไม่กรอง — เก็บไว้เทียบย้อนหลัง

                C_final, top1_prior, top3_prior = _summarize(res_final)
                _, top1_raw, top3_raw = _summarize(res_raw)

                # หมายเหตุ: v1 คิด Grad-CAM จาก argmax ของ FPE เสมอ ทำให้ heatmap อธิบาย
                # คลาสที่หน้าเว็บไม่ได้แสดง  ที่นี่ใช้คลาสเดียวกับที่รายงานออกไปเพื่อให้
                # heatmap อธิบายคำตอบจริง — ตั้งใจต่างจาก v1
                gc_relative_url = grad_camft_local(safe_filename, C_final, target_layer, source_image_path=meta['model_input_path'])
                orig_relative_url = f"/static/images/{safe_filename}.png"

                date_now = str(date.today())
                with get_db() as conn:
                    cursor = conn.cursor()
                    # เดิมเก็บ 5 แถว (แถวละ 1 กลุ่ม FP) เพื่อเทียบย้อนหลังได้ว่าถ้าใช้กลุ่มอื่น
                    # จะได้คำตอบอะไร  พอ prior เป็น per-view แล้ว "5 กลุ่ม" ไม่มีความหมายอีก
                    # จึงเก็บ 2 แถวแทน: แถวที่กรองแล้ว (คอลัมน์ FP = มุม) กับตัวดิบไม่กรอง (FP = 'RAW')
                    # ยังเทียบ "ก่อน/หลังกรอง" ย้อนหลังได้เหมือนเดิม และเป็นการเทียบที่ตรงประเด็นกว่า
                    for fp_col, t1, t3 in (
                        (view_norm or 'UNKNOWN', top1_prior, top3_prior),
                        ('RAW', top1_raw, top3_raw),
                    ):
                        cursor.execute('''
                            INSERT INTO predictions (
                                uuid, row_key, hid, did, pid, user_id, token_id, date,
                                path_ui, GC_fname, O_fname, FP_predict, FP, top1, top3_1, top3_2, top3_3
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ''', (
                            uniqueIDP, str(uuid.uuid4()), str(task.get('hid', '')), str(task.get('did', '')),
                            str(task.get('pid', '')), str(task.get('user_id', '')), str(task.get('token_id', '')),
                            date_now, safe_filename + ".png", gc_relative_url, orig_relative_url,
                            position_group[res_fp_single], fp_col, t1, t3[0], t3[1], t3[2]
                        ))

                    final_payload = {
                        'status': 'success',
                        'uuid': uniqueIDP,
                        'pid': task.get('pid'),
                        'img_path': orig_relative_url,
                        'GC_fname': gc_relative_url,
                        'Abnormalities': ABnormalities[C_final],
                        'confidence': float(res_final[C_final] * 100),
                        # มุมที่ใช้กรอง + กลุ่ม FP ที่ได้ ฝั่งเรียกตรวจย้อนได้ว่ากรองด้วยแถวไหน
                        'view_id': view_norm,
                        # ⚠️ ตั้งแต่ 6 ก.ย. 69 prior เป็น per-view แล้ว `FP` จึงเป็นแค่ป้ายกลุ่ม
                        # ตามตารางเดิม **ไม่ได้บอกว่ากรองด้วยอะไร** — ดู `prior_source` แทน
                        # (เก็บไว้เพราะฝั่งเว็บบันทึกเป็น `fp_group` และเคสเก่าอ้างค่านี้อยู่)
                        'FP': fp_name,
                        # แถวของ VIEW_PRIOR ที่ใช้กรองจริง · None = ไม่รู้จักมุม = ไม่กรอง
                        'prior_source': view_norm if prior_applied else None,
                        'FP_predict': position_group[res_fp_single],
                        'prior_applied': prior_applied,
                        # top-3 ของ "กลุ่ม FP ที่ใช้จริง" ไม่ใช่ของ FPE
                        # แต่ละช่อง: "99.34% : AB11: ..." หรือ "---" ถ้าต่ำกว่าเกณฑ์ 0.0001
                        # ⚠️ หลังคูณ prior แล้วมักเหลือรายการเดียว เพราะ prior ปิดคลาสอื่นเป็น 0
                        'top3': top3_prior,
                    }

                    cursor.execute('''
                        UPDATE tasks SET status = 'completed', result_json = ?, updated_at = ?
                        WHERE uuid = ?
                    ''', (json.dumps(final_payload), datetime.now().isoformat(), uniqueIDP))
                    conn.commit()

            tf.keras.backend.clear_session()
            
            for t in tasks_to_process:
                task_queue.task_done()

            # เรียกระบบ Garbage Collection เพื่อลบไฟล์ที่เกิน 1 เดือน (720 ชั่วโมง)
            # GC ปิดไว้ตั้งแต่ 25 ก.ย. 69 — เก็บไฟล์ผลลัพธ์ไว้ไม่มีกำหนด
            # เหตุผล: ภาพผลลัพธ์ (ภาพที่ป้อนโมเดล + GradCAM) ที่ ai_findings ของแต่ละเคส
            # อ้างถึงถูก track เข้า git เพื่อ sync ข้ามเครื่อง ถ้า GC ลบทิ้งตามอายุ
            # git จะเห็นเป็นไฟล์ถูกลบ แล้วเคสเก่าจะเปิดภาพไม่ได้
            # (ปัญหาแนวเดียวกับ HANDOFF ข้อ 8 ที่ git ลบไฟล์ที่ API เปิดใช้อยู่)
            # ตั้ง BITNET_GC_MAX_AGE_HOURS=720 ถ้าอยากเปิด GC กลับมา
            if GC_MAX_AGE_HOURS > 0:
                cleanup_garbage_files(max_age_hours=GC_MAX_AGE_HOURS)

        except Exception as e:
            print(f"❌ Critical Worker Error: {e}")

worker_thread = threading.Thread(target=process_batch_worker, daemon=True)
worker_thread.start()

#################### 3. API Endpoints 🌷 ####################

@app.route('/predict', methods=['POST'])
def predict_queue_endpoint():
    try:
        data = request.get_json(force=True)
        all_tasks = data if isinstance(data, list) else [data]
        if not all_tasks:
            return jsonify({"status": "error", "message": "No tasks provided"}), 400
    except Exception as e:
        return jsonify({"status": "error", "message": "Invalid JSON", "details": str(e)}), 400

    queued_ids = []
    now_iso = datetime.now().isoformat()

    with get_db() as conn:
        cursor = conn.cursor()
        for task in all_tasks:
            uniqueIDP = str(uuid.uuid4())
            task['uniqueIDP'] = uniqueIDP
            
            user_id = str(task.get('user_id', 'guest'))
            token_id = str(task.get('token_id', 'bypass'))
            img_url = str(task.get('img_path', ''))
            # ตั้งค่าให้ชัดเจนตั้งแต่ตอนรับงาน จะได้ไม่ต้องเดาใน worker
            task['pre_cropped'] = bool(task.get('pre_cropped', False))
            # มุมสแกนตาม SOP — รับได้ทั้ง view_id (ฝั่งเว็บ) และ Position (ชื่อเดิมของ v1)
            # ไม่ส่งมาก็ได้ จะตกเป็น FPE = ไม่กรอง เหมือนพฤติกรรมก่อนหน้านี้
            task['view_id'] = str(task.get('view_id') or task.get('Position') or '').strip().upper()

            cursor.execute('''
                INSERT INTO requests_log (uuid, date, user_id, token_id, img_url, status)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (uniqueIDP, now_iso, user_id, token_id, img_url, 'queued'))

            cursor.execute('''
                INSERT INTO tasks (uuid, user_id, token_id, status, created_at, updated_at)
                VALUES (?, ?, ?, 'pending', ?, ?)
            ''', (uniqueIDP, user_id, token_id, now_iso, now_iso))

            task_queue.put(task)
            queued_ids.append(uniqueIDP)
        
        conn.commit()

    return jsonify({
        "status": "queued",
        "message": "Tasks successfully submitted to local queue",
        "task_ids": queued_ids
    }), 202

@app.route('/check_status', methods=['POST'])
def check_status_endpoint():
    try:
        req_data = request.get_json(force=True)
        task_ids = req_data.get('task_ids', [])
        if isinstance(task_ids, str):
            task_ids = [task_ids]
    except Exception as e:
        return jsonify({"status": "error", "message": "Invalid JSON request"}), 400

    if not task_ids:
        return jsonify({"status": "error", "message": "No task_ids provided"}), 400

    results = []
    with get_db() as conn:
        cursor = conn.cursor()
        placeholders = ','.join(['?'] * len(task_ids))
        cursor.execute(f"SELECT uuid, status, result_json, updated_at FROM tasks WHERE uuid IN ({placeholders})", task_ids)
        rows = cursor.fetchall()

        for row in rows:
            res_data = json.loads(row['result_json']) if row['result_json'] else None
            results.append({
                "uuid": row['uuid'],
                "status": row['status'],
                "result": res_data,
                "updated_at": row['updated_at']
            })

    return jsonify({"status": "success", "tasks": results}), 200

@app.route('/static/images/<path:filename>')
def serve_image(filename):
    return send_from_directory(IMAGE_DIR, filename)

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5001, debug=False)