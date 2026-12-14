# ไฟล์โมเดล AI (ไม่อยู่ใน git)

ดาวน์โหลด 4 ไฟล์จาก GitHub Release `v1.0.0.00-rc1` มาไว้ในโฟลเดอร์นี้ (ชื่อไฟล์ตาม WI-SV-01-01)
แล้ววางในพาธที่ระบบอ่านและตรวจค่าแฮชตาม WI ข้อ 6.3.3:

```bash
gh release download v1.0.0.00-rc1 --repo <เจ้าของ>/bitnet-staging -D models
sudo mkdir -p /opt/bitnet/models
sudo cp models/*.h5 models/*.pkl models/*.pt /opt/bitnet/models/
sudo chmod 444 /opt/bitnet/models/*
cd /opt/bitnet/models && sha256sum -c ~/release/bitnet-1.0.0.00-rc1/MODELS.sha256
```

ค่าแฮชต้องตรงกับ `MODELS.sha256` และกับ SR (FM-DS-01-17) ส่วนที่ 2 ทุกไฟล์
ชื่อไฟล์ที่โค้ดโหลดต่างจากชื่อตาม WI ดูคู่ชื่อใน `MODEL_MAP.tsv` (deploy.sh สร้าง symlink ให้)
