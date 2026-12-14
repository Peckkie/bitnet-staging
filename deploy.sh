#!/usr/bin/env bash
# BiTNeT · เปิดบริการบนระบบจำลอง (Staging) · WI-SV-01-01 ข้อ 6.3.3-6.3.4
# ใช้กับชุด v1.0.0.00-rc1 ซึ่งยังไม่อนุมัติปล่อย ห้ามใช้กับ Production
# ร่างโดย SV 14/12/2569 · ยังไม่เคยรันบน bitnet-stg · DS ต้องทบทวนก่อนใช้จริง
#
# วิธีใช้: รัน install.sh และวางไฟล์โมเดลก่อน แล้ว  sudo bash deploy.sh
# สคริปต์ตรวจว่า .env มีอยู่ สิทธิ์ 600 และไม่มีค่าว่าง โดยไม่แสดงค่าในไฟล์
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
[ "$(id -u)" = 0 ] || { echo "ต้องรันด้วย sudo"; exit 1; }
BITNET_HOME="${BITNET_HOME:-/opt/bitnet}"
VER="$(cat "$HERE/VERSION")"
DEST="$BITNET_HOME/releases/$VER"
ENVF="$BITNET_HOME/.env"
UNIT=/etc/systemd/system/bitnet-stg-api.service
LOG="$HERE/deploy_${VER}_$(date +%Y%m%d-%H%M%S).log"
exec > >(tee "$LOG") 2>&1
echo "# BiTNeT deploy.sh · เวอร์ชัน $VER · $(hostname) · $(date '+%Y-%m-%d %H:%M:%S %z')"
[ -d "$DEST" ] || { echo "ไม่พบ $DEST ให้รัน install.sh ก่อน"; exit 1; }

echo "== 1) ตรวจไฟล์ .env (WI ข้อ 6.3.2)"
[ -f "$ENVF" ] || { echo "ไม่พบ $ENVF"; exit 1; }
perm="$(stat -c %a "$ENVF")"
[ "$perm" = 600 ] || { echo "สิทธิ์ .env เป็น $perm ต้องเป็น 600"; exit 1; }
empty="$(grep -E '^[A-Za-z0-9_]+=[[:space:]]*$' "$ENVF" | cut -d= -f1 | tr '\n' ' ' || true)"
[ -z "$empty" ] || { echo "ค่าว่างใน .env: $empty"; exit 1; }
ls -l "$ENVF"
set -a; . "$ENVF"; set +a
SVC_USER="${BITNET_SERVICE_USER:-bitnet}"
VENV="${BITNET_VENV:-/opt/bitnet/venv}"
MODELS="${BITNET_MODELS:-/opt/bitnet/models}"
PORT="${BITNET_PORT:-5001}"

echo "== 2) ตรวจค่าแฮชไฟล์โมเดลใน $MODELS เทียบ MODELS.sha256 (WI ข้อ 6.3.3)"
if ! ( cd "$MODELS" && sha256sum -c "$DEST/MODELS.sha256" ); then
  echo "ไฟล์โมเดลไม่ครบหรือค่าแฮชไม่ตรง ห้ามเปิดบริการ"; exit 1
fi
chmod 0444 "$MODELS"/*.h5 "$MODELS"/*.pkl "$MODELS"/*.pt
ls -l "$MODELS"

echo "== 3) เชื่อมชื่อไฟล์ตาม WI กับชื่อที่โค้ดโหลด (MODEL_MAP.tsv)"
while IFS=$'\t' read -r wi code; do
  case "$wi" in ''|'#'*) continue ;; esac
  ln -sfn "$MODELS/$wi" "$DEST/USAI2025-Server-AI/model/$code"
  echo "  model/$code -> $MODELS/$wi"
done < "$DEST/MODEL_MAP.tsv"

echo "== 4) บัญชีที่ใช้รันบริการ: $SVC_USER"
id "$SVC_USER" >/dev/null 2>&1 || useradd --system --home-dir "$BITNET_HOME" --shell /usr/sbin/nologin "$SVC_USER"
chown -R "$SVC_USER": "$DEST"

echo "== 5) ชี้ current ไปที่ $VER และติดตั้ง systemd unit"
ln -sfn "$DEST" "$BITNET_HOME/current"
sed -e "s#@BITNET_HOME@#$BITNET_HOME#g" -e "s#@VENV@#$VENV#g" -e "s#@USER@#$SVC_USER#g" \
    "$HERE/deploy/bitnet-stg-api.service" > "$UNIT"
systemctl daemon-reload
systemctl enable bitnet-stg-api.service
systemctl restart bitnet-stg-api.service

echo "== 6) รอแอปโหลดโมเดลและตอบที่พอร์ต $PORT (สูงสุด 300 วินาที)"
code=000
for i in $(seq 1 60); do
  code="$(curl -s -o /dev/null -w '%{http_code}' -X POST -H 'Content-Type: application/json' \
          -d '{"task_ids":[]}' "http://127.0.0.1:$PORT/check_status" || true)"
  [ "$code" != 000 ] && break
  sleep 5
done
echo "HTTP $code จาก /check_status"
systemctl --no-pager status bitnet-stg-api.service | head -15 || true
[ "$code" != 000 ] || { echo "แอปยังไม่ตอบ ตรวจด้วย journalctl -u bitnet-stg-api -n 100"; exit 1; }

echo "== เสร็จ ขั้นต่อไปตาม WI-SV-01-01"
echo "  6.3.5  ตรวจ HTTPS ผ่าน nginx ของ bitnet-stg (HTTP ต้องเปลี่ยนไป HTTPS · TLS 1.2 ขึ้นไป)"
echo "  6.3.6  ทดสอบชุดภาพอ้างอิง อย่างน้อย 1 ภาพต่อคลาส ครบ 9 กลุ่ม เทียบผลอ้างอิง"
echo "  6.3.7  ตรวจความปลอดภัยตาม SIVR ส่วนที่ 5 แล้วแจ้ง QC ตรวจตาม QUS แบบ Pre-deployment"
echo "บันทึกการเปิดบริการ: $LOG"
