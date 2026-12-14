#!/usr/bin/env bash
# BiTNeT · ติดตั้งบนระบบจำลอง (Staging) · WI-SV-01-01 ข้อ 6.3.1
# ใช้กับชุด v1.0.0.00-rc1 ซึ่งยังไม่อนุมัติปล่อย ห้ามใช้กับ Production
# ร่างโดย SV 14/12/2569 · ยังไม่เคยรันบน bitnet-stg · DS ต้องทบทวนก่อนใช้จริง
#
# วิธีใช้ (บนเครื่อง Staging ในโฟลเดอร์ที่ clone repository นี้):  sudo bash install.sh
#   ค่าเริ่มต้น  BITNET_HOME=/opt/bitnet  BITNET_VENV=/opt/bitnet/venv  PYTHON=python3.10
#   เปลี่ยนได้ เช่น  sudo PYTHON=python3.11 bash install.sh
# สคริปต์ไม่อ่านและไม่แสดงค่าใน .env
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BITNET_HOME="${BITNET_HOME:-/opt/bitnet}"
BITNET_VENV="${BITNET_VENV:-/opt/bitnet/venv}"
PYTHON="${PYTHON:-python3.10}"
VER="$(cat "$HERE/VERSION")"
DEST="$BITNET_HOME/releases/$VER"
LOG="$HERE/install_${VER}_$(date +%Y%m%d-%H%M%S).log"
exec > >(tee "$LOG") 2>&1

echo "# BiTNeT install.sh · เวอร์ชัน $VER · $(hostname) · $(date '+%Y-%m-%d %H:%M:%S %z')"
echo "# install.sh sha256: $(sha256sum "$0" | cut -d' ' -f1)"

echo "== 1) ตรวจค่าแฮชไฟล์ในชุดติดตั้งเทียบ SHA256SUMS (WI ข้อ 6.1)"
if ! ( cd "$HERE" && sha256sum -c --quiet SHA256SUMS ); then
  echo "ค่าแฮชไม่ตรง หยุดติดตั้ง และส่งคืนฝ่ายออกแบบและพัฒนา (WI ข้อ 6.1.4)"; exit 1
fi
echo "ตรงทุกไฟล์ ($(wc -l < "$HERE/SHA256SUMS") ไฟล์)"

echo "== 2) คัดลอกชุดติดตั้งไปที่ $DEST"
if [ -e "$DEST" ]; then
  echo "มี $DEST อยู่แล้ว ไม่เขียนทับ ตรวจก่อนว่าต้องติดตั้งซ้ำหรือไม่"; exit 1
fi
mkdir -p "$DEST" "$BITNET_HOME/models"
cp -a "$HERE/USAI2025-Server-AI" "$HERE/VERSION" "$HERE/RELEASE.txt" "$HERE/SHA256SUMS" \
      "$HERE/MODELS.sha256" "$HERE/models/MODEL_MAP.tsv" "$HERE/requirements.txt" "$DEST/"
mkdir -p "$DEST/USAI2025-Server-AI/model"

echo "== 3) สร้าง Python venv และติดตั้งไลบรารีตาม requirements.txt"
command -v "$PYTHON" >/dev/null || { echo "ไม่พบ $PYTHON (TensorFlow 2.19 ต้องใช้ Python 3.9-3.12)"; exit 1; }
[ -x "$BITNET_VENV/bin/python" ] || "$PYTHON" -m venv "$BITNET_VENV"
"$BITNET_VENV/bin/python" -m pip install --upgrade pip
"$BITNET_VENV/bin/python" -m pip install -r "$HERE/requirements.txt"

echo "== 4) บันทึกไลบรารีที่ติดตั้งจริง ใช้เทียบ SBOM ใน SIVR ส่วนที่ 3.2"
"$BITNET_VENV/bin/python" -m pip freeze > "$DEST/pip_freeze_installed.txt"
echo "$(wc -l < "$DEST/pip_freeze_installed.txt") รายการ -> $DEST/pip_freeze_installed.txt"
"$BITNET_VENV/bin/python" - <<'PY'
import sklearn, tensorflow as tf, torch
print("TensorFlow", tf.__version__, "GPU:", [d.name for d in tf.config.list_physical_devices("GPU")])
print("PyTorch", torch.__version__, "CUDA:", torch.cuda.is_available())
PY

echo "== เสร็จ ขั้นต่อไปตาม WI-SV-01-01"
echo "  6.3.2  sudo cp $HERE/.env.example $BITNET_HOME/.env แล้วกรอกค่า และ sudo chmod 600 $BITNET_HOME/.env"
echo "  6.3.3  sudo cp $HERE/models/*.h5 $HERE/models/*.pkl $HERE/models/*.pt $BITNET_HOME/models/ แล้ว sudo chmod 444 $BITNET_HOME/models/*"
echo "  6.3.4  sudo bash $HERE/deploy.sh"
echo "บันทึกการติดตั้ง: $LOG"
