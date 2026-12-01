#!/usr/bin/env bash
# One-shot setup for Ubuntu 22.04/24.04 on EC2. Run from anywhere inside the cloned repo:
#   bash deploy/setup_ec2.sh
# Optional password gate for the showcase (recommended on a public IP):
#   BASIC_AUTH_USER=demo BASIC_AUTH_PASS='choose-a-password' bash deploy/setup_ec2.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_USER="${SUDO_USER:-$(id -un)}"
SERVICE=cyber-exfil

echo ">> Repo: $REPO_DIR  | user: $APP_USER"

echo ">> Installing system packages"
sudo apt-get update -y
sudo apt-get install -y python3-venv python3-pip git nginx libgomp1 apache2-utils

echo ">> Creating virtualenv"
python3 -m venv "$REPO_DIR/.venv"
"$REPO_DIR/.venv/bin/pip" install --upgrade pip wheel

echo ">> Installing CPU-only PyTorch (much smaller than the default CUDA build)"
"$REPO_DIR/.venv/bin/pip" install torch --index-url https://download.pytorch.org/whl/cpu

echo ">> Installing app requirements"
"$REPO_DIR/.venv/bin/pip" install -r "$REPO_DIR/requirements.txt"

echo ">> Installing systemd service"
sed -e "s#__REPO_DIR__#$REPO_DIR#g" -e "s#__APP_USER__#$APP_USER#g" \
    "$REPO_DIR/deploy/$SERVICE.service" | sudo tee /etc/systemd/system/$SERVICE.service >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable --now $SERVICE

echo ">> Configuring nginx (port 80 -> Streamlit on 127.0.0.1:8501)"
sudo cp "$REPO_DIR/deploy/nginx.conf" /etc/nginx/sites-available/$SERVICE
sudo ln -sf /etc/nginx/sites-available/$SERVICE /etc/nginx/sites-enabled/$SERVICE
sudo rm -f /etc/nginx/sites-enabled/default

if [[ -n "${BASIC_AUTH_USER:-}" && -n "${BASIC_AUTH_PASS:-}" ]]; then
  echo ">> Enabling basic auth for user '$BASIC_AUTH_USER'"
  sudo htpasswd -bc /etc/nginx/.htpasswd-$SERVICE "$BASIC_AUTH_USER" "$BASIC_AUTH_PASS"
  sudo sed -i 's|# auth_basic |auth_basic |; s|# auth_basic_user_file|auth_basic_user_file|' /etc/nginx/sites-available/$SERVICE
fi

sudo nginx -t
sudo systemctl restart nginx

IP="$(curl -s --max-time 3 http://169.254.169.254/latest/meta-data/public-ipv4 || true)"
echo
echo "Done. Open: http://${IP:-<EC2-public-IP>}/"
echo "Logs: sudo journalctl -u $SERVICE -f"
