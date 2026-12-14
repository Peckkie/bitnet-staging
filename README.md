# BiTNeT · ชุดทดสอบบนระบบจำลอง (Staging) 1.0.0.00-rc1

> **ยังไม่อนุมัติปล่อย (ไม่ใช่ Released Master Version)** ใช้ทดสอบบนระบบจำลอง bitnet-stg ตาม QP-SV-01 ข้อ 5.1 และ WI-SV-01-01 ข้อ 6.1-6.4 เท่านั้น
> ห้ามติดตั้งบน Production จนกว่า SR (FM-DS-01-17) ส่วนที่ 5 จะลงนามอนุมัติ และ QC/QMR ลงนาม QUS แบบ Pre-deployment

## ที่มาของโค้ด

| รายการ | ค่า |
|---|---|
| repository ต้นทาง (DS) | github.com/tanpharamut/bitnet-server-macos-2026 |
| branch / commit | `feat/fixcrop-pipeline` · `0e1b79ee524299d9b6d2859760a42c504e210f3b` |
| วันที่ commit / ผู้ commit | 2026-11-03 12:57:17 +0700 · tanpharamut |
| โค้ดแอป | `USAI2025-Server-AI/appserv-2026-macos-3.py` คัดลอกตรงตัว sha256 `b2c6d001fad714693f3844c9ec807681ec6f4e1845c75df65add20c531432685` |
| YOLOv5 | ultralytics/yolov5 commit `9bcc32a5bf5a823707e47a1167fc87d6050e60f4` (105 ไฟล์ · GPL-3.0) |
| เวอร์ชันซอฟต์แวร์ / โมเดล | 1.0.0.00-rc1 / BiTNeT Version 1.0.0.00 (9 กลุ่ม) |

## สิ่งที่อยู่ใน repository

| ไฟล์ | ใช้ทำอะไร | ข้อใน WI-SV-01-01 |
|---|---|---|
| `USAI2025-Server-AI/appserv-2026-macos-3.py` | แอป API ของ BiTNeT (Flask พอร์ต 5001) | 6.3.1 |
| `USAI2025-Server-AI/yolov5/` | ไลบรารี YOLOv5 ที่แอปโหลดแบบ local | 6.3.1 |
| `models/` | ที่ดาวน์โหลดไฟล์โมเดลจาก Release · `MODEL_MAP.tsv` คู่ชื่อตาม WI กับชื่อที่โค้ดโหลด | 6.1.1, 6.3.3 |
| `install.sh` | ตรวจแฮช คัดลอกชุดติดตั้ง สร้าง venv ติดตั้งไลบรารี บันทึก pip freeze | 6.3.1 |
| `.env.example` | ไฟล์ตั้งค่าตัวอย่าง ไม่มีรหัสผ่านหรือคีย์ | 6.3.2 |
| `deploy.sh` | ตรวจ .env และแฮชโมเดล ติดตั้ง systemd unit เปิดบริการ ตรวจว่าแอปตอบ | 6.3.3-6.3.4 |
| `deploy/bitnet-stg-api.service` | systemd unit ของแอป | 6.3.4 |
| `requirements.txt` | ไลบรารีที่ล็อกเวอร์ชัน | 6.3.1 |
| `requirements-freeze-macos-2569-12-04.txt` | pip freeze ฉบับเต็มของ env ที่รันจริง 04/12/2569 (อ้างอิง) | 6.3.1 |
| `MODELS.sha256` | ค่าแฮชไฟล์โมเดล 4 ไฟล์ | 6.1.3, 6.3.3 |
| `SHA256SUMS` | ค่าแฮชทุกไฟล์ใน repository ยกเว้นตัวเอง | 6.1 |
| `VERSION`, `RELEASE.txt` | เวอร์ชันและบันทึกที่มาของชุดนี้ | 6.1.1 |

## ไฟล์โมเดล (แนบใน GitHub Release `v1.0.0.00-rc1` ไม่อยู่ใน git)

ชื่อไฟล์ตั้งตาม WI-SV-01-01 (ภาพที่ 1, 2 และ 9) ส่วนโค้ดยังโหลดชื่อเดิม `deploy.sh` จึงสร้าง symlink ตาม `models/MODEL_MAP.tsv` ให้ โดยไม่แก้โค้ด

| ชื่อไฟล์ (ตาม WI) | ชื่อที่โค้ดโหลด | หน้าที่ | ขนาด (ไบต์) | SHA-256 |
|---|---|---|---|---|
| `EfficientNetB5_456_15class.h5` | `modelEffNetB5_ML-unlearn_unfreezeB4-B7-R2.h5` | EfficientNet-B5 ภาพ 456x456 จำแนก 15 กลุ่มย่อย (รวมเป็น 9 กลุ่ม) | 223,250,512 | `386d13dbb5edc4c78d5b9bb6742f434bd73e5dd924e3e5e6f7c4a095a964de78` |
| `RandomForest_15class.pkl` | `modelrf_EffNet5_b5_1FC_cross_15AB_15AB.pkl` | Random Forest ต่อท้าย EfficientNet-B5 (15 กลุ่มย่อย) | 6,151,424 | `61c79a62be604c61b8d07c8ce2876440a88fdc7fcd2bb6cb166a8b492687e676` |
| `EfficientNetB5_456_5FP.h5` | `B5R2b5_5FP_1FC_Full_1.h5` | EfficientNet-B5 ภาพ 456x456 จำแนกกลุ่ม FP (modelFP) | 220,460,576 | `0b3c992c0325afc7eafdb45eecbc3c90713eeeb9be2bc125b8a6ef886bfba4d9` |
| `YOLOv5_FanDetect.pt` | `Modelyolo5_FanDetect.pt` | YOLOv5 หาบริเวณภาพอัลตราซาวด์ ใช้ครอบภาพก่อนจำแนก | 14,402,357 | `0d46aa9b9fa337232e812b6c0b78d160d9a99149961a8fb824e40786a95eab23` |

## ขั้นตอนติดตั้งบนระบบจำลอง

1. **6.1 รับมอบ** clone tag `v1.0.0.00-rc1` ดาวน์โหลดไฟล์โมเดลจาก Release แล้วตรวจแฮชกับ SR ส่วนที่ 2 (บันทึกใน SIVR ส่วนที่ 2)
   ```bash
   git clone --branch v1.0.0.00-rc1 <URL ของ repository> ~/release/bitnet-1.0.0.00-rc1
   cd ~/release/bitnet-1.0.0.00-rc1
   gh release download v1.0.0.00-rc1 -D models
   sha256sum -c SHA256SUMS
   (cd models && sha256sum -c ../MODELS.sha256)
   ```
2. **6.2 เตรียมเซิร์ฟเวอร์** ตามสเปกขั้นต่ำและการตั้งค่าความปลอดภัยใน WI ข้อ 6.2 (บันทึก SIVR ส่วนที่ 4.1 และ 5)
3. **6.3.1** `sudo bash install.sh`
4. **6.3.2** `sudo cp .env.example /opt/bitnet/.env` กรอกค่า แล้ว `sudo chmod 600 /opt/bitnet/.env`
5. **6.3.3** วางไฟล์โมเดลในพาธที่ระบบอ่าน ตั้งเป็นอ่านอย่างเดียว แล้วตรวจแฮชอีกครั้ง
   ```bash
   sudo cp models/*.h5 models/*.pkl models/*.pt /opt/bitnet/models/
   sudo chmod 444 /opt/bitnet/models/*
   cd /opt/bitnet/models && sha256sum -c ~/release/bitnet-1.0.0.00-rc1/MODELS.sha256
   ```
6. **6.3.4** `sudo bash deploy.sh` (ตรวจ .env และแฮชโมเดล เชื่อมชื่อไฟล์ เปิดบริการ)
7. **6.3.5-6.3.7** ตรวจ HTTPS ทดสอบชุดภาพอ้างอิง ตรวจความปลอดภัย แล้วแจ้ง QC ตรวจตาม QUS แบบ Pre-deployment (6.4)

## เทียบกับภาพตัวอย่างใน WI-SV-01-01

| เรื่อง | ในภาพตัวอย่างของ WI | ในชุดนี้ |
|---|---|---|
| โฟลเดอร์รับมอบ | `~/release/bitnet-1.0.0.00` | `~/release/bitnet-1.0.0.00-rc1` |
| ไฟล์โมเดล | 2 ไฟล์ (`EfficientNetB5_456_15class.h5`, `RandomForest_15class.pkl`) | 4 ไฟล์ ชื่อตามรูปแบบเดียวกัน เพิ่ม `EfficientNetB5_456_5FP.h5` และ `YOLOv5_FanDetect.pt` ที่โค้ดโหลดจริง |
| ขนาดและค่าแฮชโมเดล | เป็นค่าตัวอย่าง | ค่าจริงตามตารางด้านบน |
| พาธโมเดล | `/opt/bitnet/models` | `/opt/bitnet/models` |
| ชุดภาพอ้างอิง | โฟลเดอร์ `reference_images/` | ไม่อยู่ในชุดนี้ (ภาพอัลตราซาวด์ไม่เก็บใน GitHub) รอ DS ส่งมอบ STD-AISIM150 |
| เอกสาร SR, SBOM, IFU | ไฟล์ PDF ในโฟลเดอร์รับมอบ | ฉบับร่างอยู่ใน `docs/` บน branch main (commit หลัง tag) · ฉบับลงนามจะแทนที่ภายหลัง |

## ค่าลับ

รุ่นนี้แอปไม่อ่านรหัสผ่านหรือคีย์จาก `.env` จึงไม่มีค่าลับที่ต้องส่งแยก
ห้าม commit `.env` และห้ามถ่ายภาพเนื้อหาใน `.env` ถ้ารุ่นถัดไปต้องใช้ค่าลับ ให้ดึงจาก Azure Key Vault (IR C-006)

## ข้อบกพร่องที่ทราบ (ใส่ใน SR ส่วนที่ 4)

| รหัส | เรื่อง | ผลต่อการทดสอบ Staging |
|---|---|---|
| RC1-01 | Token ว่างหรือ `bypass` ผ่านการตรวจสิทธิ์ (`check_token_local`) | คำขอที่ไม่มี Token จะไม่ได้ 401 · ฉบับแก้อยู่ใน branch `feat/ia-token-401-403` (7f9d4c5) ซึ่ง SV ทำไว้ ยังไม่ผ่านการทบทวนของ DS |
| RC1-02 | ไม่จำกัด 1-15 ภาพต่อคำขอ (422) และอัตราคำขอ (429) ตาม SLA ข้อ 8.1 | ฉบับแก้อยู่ใน branch `feat/ia-limit-422-429` (8358233) ยังไม่รวม |
| RC1-03 | แอปไม่แสดงเวอร์ชัน (WI ข้อ 6.5.3 · TT หัวข้อ 3) | ตรวจเวอร์ชันจากไฟล์ `VERSION` และ tag แทน |
| RC1-04 | ไฟล์ Random Forest สร้างด้วย scikit-learn 0.23.2 แต่ env ใช้ 1.0.2 มีคำเตือนตอนโหลด | ซ้อม 04/12/2569 ภาพอ้างอิง 9/9 ผ่าน ต้องให้ DS ยืนยัน |
| RC1-05 | ชุดนี้ยังไม่เคยติดตั้งบน Linux · env ที่ทดสอบแล้วเป็น macOS · bitnet-stg เป็น Ubuntu 18.04 ไดรเวอร์ 510 / CUDA 11.6 แต่ TensorFlow 2.19 ใช้ CUDA 12 และ Python 3.9-3.12 | อาจต้องรันบน CPU หรือปรับเวอร์ชัน ผลการติดตั้งรอบนี้ใช้ยืนยัน |
| RC1-06 | ฐานข้อมูล Token (`local_database.db`) อยู่ในโฟลเดอร์ของแต่ละรุ่น | สลับรุ่นแล้ว Token เดิมไม่ตามไป ต้องย้ายฐานข้อมูลก่อนสลับ |

## สิทธิ์การเข้าถึง

| บทบาท | สิทธิ์ใน repository |
|---|---|
| ควบคุมเอกสาร (DC) | Admin (ผู้ดูแล repository) |
| ออกแบบและพัฒนา (DS) | Maintain (แก้โค้ดและออก tag) |
| ติดตั้งและบริการ (SV) | Read (ติดตั้งตาม tag) |
| ควบคุมคุณภาพ (QC) | Read |

repository นี้จัดทำครั้งแรกโดย SV แทน DC ตามที่ DC มอบหมาย (14/12/2569) · บันทึกสิทธิ์ใน ACR (FM-DC-01-07)
