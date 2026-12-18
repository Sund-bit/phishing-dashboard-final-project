#!/usr/bin/env bash
# Sets up PhishGuard on a fresh Ubuntu VM in Azure (also works on AWS EC2 or any Ubuntu server).
# Run on the VM after you SSH in:
#   curl -fsSL https://raw.githubusercontent.com/Sund-bit/phishing-dashboard-final-project/main/deploy/azure-vm-setup.sh | bash
# Network Security Group (Azure) / security group (AWS): allow inbound TCP 22 (SSH) and TCP 80 (HTTP).
set -euo pipefail
APP=/opt/phishguard
REPO=https://github.com/Sund-bit/phishing-dashboard-final-project.git

echo "== 1. Swap memory (free VM sizes have 1 GB RAM; building the images needs more)"
if ! swapon --show | grep -q /swapfile; then
  sudo fallocate -l 4G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  grep -q '/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
fi
free -h

echo "== 2. Docker, Docker Compose and Git"
sudo apt-get update
sudo apt-get install -y docker.io docker-compose-v2 git
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"

echo "== 3. Code"
if [ ! -d "$APP/.git" ]; then sudo git clone "$REPO" "$APP"; fi
cd "$APP"
sudo git pull --ff-only

echo "== 4. Settings: dashboard on port 80"
[ -f .env ] || sudo cp .env.example .env
sudo sed -i 's/^FRONTEND_PORT=.*/FRONTEND_PORT=80/' .env

echo "== 5. Build and start the three containers (first time 10-20 minutes on a small VM)"
sudo docker compose up -d --build
sudo docker compose ps

IP=$(curl -s https://api.ipify.org || true)
echo "Open: http://${IP}/        API health: http://${IP}/api/health"
