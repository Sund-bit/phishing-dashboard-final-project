# syntax=docker/dockerfile:1
# Throw-away Ansible control container for Windows / macOS users (Ansible does not run on Windows).
# It is not part of compose.yaml: it runs once and is removed (--rm), so the app stays at its three service containers.
#   docker build -t phishguard-ansible ansible
#   docker run --rm -v /var/run/docker.sock:/var/run/docker.sock phishguard-ansible
FROM python:3.11-slim
WORKDIR /ansible
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["ansible-playbook", "-i", "inventory.ini", "install_monitoring.yml"]
