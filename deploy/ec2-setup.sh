#!/usr/bin/env bash
# Manual alternative to ansible/setup_ec2.yml. Run on a fresh Ubuntu EC2 instance:
#   curl -fsSL https://raw.githubusercontent.com/Sund-bit/phishing-dashboard-final-project/main/deploy/ec2-setup.sh | bash
set -euo pipefail
sudo apt-get update
sudo apt-get install -y docker.io docker-compose-v2 git
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"
if [ ! -d /opt/phishguard/.git ]; then
  sudo git clone https://github.com/Sund-bit/phishing-dashboard-final-project.git /opt/phishguard
fi
cd /opt/phishguard
sudo git pull --ff-only
[ -f .env ] || sudo cp .env.example .env
sudo sed -i 's/^FRONTEND_PORT=.*/FRONTEND_PORT=80/' .env
sudo docker compose up -d --build
sudo docker compose ps
echo "Open: http://$(curl -s http://checkip.amazonaws.com)/"
