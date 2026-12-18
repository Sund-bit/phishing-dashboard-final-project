# Beyond 99.9%: Shortcut-Robust Phishing URL Detection on LegitPhish

**Author:** Sundas Maria Hayat (Roll No. 232015)

**Problem.** Phishing URL detectors trained on LegitPhish (Potpelwar et al., *Data in Brief* 63, 111972, 2025)
reach about 99.9 % accuracy, but they learn format shortcuts of the dataset instead of phishing behaviour.
Cheap attacker edits (free HTTPS, a registered domain instead of an IP, a bare homepage URL) evade them,
and normal legitimate pages (inner pages, plain-HTTP sites) are flagged as phishing. The LegitPhish paper
lists exactly this as a limitation (no "intentionally modified or disguised" phishing URLs) and names
robustness against evasion as future work.

**What this repository contains**

* **Baseline:** Random Forest and Gradient Boosting, the standard classifiers for this task. The LegitPhish
  paper is a dataset paper and trains no models itself.
* **New models:** XGBoost and LightGBM.
* **Protocol:** stratified 80 % / 20 % train/test split, `random_state = 42`. Metrics: Accuracy, Precision,
  Recall, F1-score, ROC-AUC (+ MCC, confusion matrix).
* **Main novelty:**
  1. a shortcut audit of LegitPhish
  2. a robustness benchmark of attacker edits and normal page variations, built only from test URLs
  3. **mixed format-randomised training (FRT)** combined with **29 suspicious-domain features** and an
     interpretable risk score (SDRS), validated on a second dataset (PhiUSIIL), with a character-level
     CNN and with significance tests

## Capstone pipeline at a glance

| Step | What is in this repository |
| --- | --- |
| 1. Research and dataset | `data/` (LegitPhish), `ml/` experiments, `paper/` |
| 2. Multi-tech stack | **PHP REST API** (`backend/`), **Flask ML service** (`ml-service/`), **Angular** UI (`frontend/`), CORS for local development |
| 3. Git and GitHub | `main` + `dev` branches, `.gitignore`, `.env.example` |
| 4. Decoupled CI | `backend-ci.yml`, `ml-service-ci.yml`, `frontend-ci.yml`, `integration-e2e.yml` (quality gate) |
| 5. Docker | multi-stage `frontend/`, `backend/` and `ml-service/` Dockerfiles, `.dockerignore` in each, one `compose.yaml` |
| 6. Cloud VM (Azure / AWS EC2) | `deploy-azure.yml` and `deploy-ec2.yml` (CD over SSH), `ansible/setup_ec2.yml`, `deploy/azure-vm-setup.sh`, `deploy/ec2-setup.sh` |
| 7. Ansible | `ansible/inventory.ini` (the three containers), `ansible/install_monitoring.yml` (idempotent) |
| 8. Paper | `paper/main.tex` (Elsevier format, DevOps section) + `paper/Phishing_paper.pdf` |

## Architecture: three containers

```
Browser ──► frontend container (Nginx + Angular build, port 4200)
                 │  /api/*
                 ▼
            backend container (PHP 8.3 REST API on Apache, port 5000)
                 │  HTTP + JSON  (http://ml:8000/predict)
                 ▼
            ml container (Flask + gunicorn, port 8000): D6 XGBoost, 45 features
```

PHP owns the public API (routing, validation, CORS, research tables). Flask only runs the model.
The browser never calls Flask directly, so Flask needs no CORS.

| Route (PHP) | Method | Returns |
| --- | --- | --- |
| `/api/health` | GET | status, PHP version, whether the Flask ML service is up |
| `/api/model` | GET | model, threshold (1% false alarms), test metrics |
| `/api/results/baseline` | GET | 4 models on the standard 80/20 benchmark |
| `/api/results/robustness` | GET | D0-D6 robustness results (mean of 3 seeds) |
| `/api/predict` | POST | `{"url": "..."}` -> phishing/legitimate, probability, SDRS, reasons |

## Project structure

```
backend/                     PHP REST API  (container 2)
  public/index.php           router: all /api routes
  src/                       Http (JSON, CORS), Validator, Inference (HTTP client for Flask), Results (CSV -> JSON)
  apache/api.conf            Apache site (FallbackResource -> index.php)
  tests/php/run_tests.php    PHP unit tests
  Dockerfile                 multi-stage: php-cli check stage (lint + tests) -> PHP/Apache runtime
ml-service/                  Flask ML service  (container 3)
  app.py                     Flask routes: /health, /model, /predict
  predict.py                 prediction + TreeSHAP reasons
  features.py, novelty_features.py, model/   45 features + exported D6 XGBoost
  tests/                     pytest: Flask routes and model
  Dockerfile                 multi-stage: Python venv build -> slim runtime with gunicorn
frontend/                    Angular dashboard  (container 1)
  src/environments/          apiBase: '' in Docker (Nginx proxy), localhost:5000 with npm start
  nginx.conf                 serves the app, forwards /api/* to the backend
  Dockerfile                 multi-stage: Node build -> Nginx runtime
compose.yaml                 the three services, ports, health checks, start order
.env.example                 settings template (copy to .env)
ansible/                     inventory.ini, install_monitoring.yml, setup_ec2.yml, Dockerfile (Windows)
deploy/ec2-setup.sh          manual EC2 setup script
.github/workflows/           backend-ci, ml-service-ci, frontend-ci, integration-e2e, deploy-pages, deploy-ec2
ml/                          research code (features, experiments, export_model.py)
paper/                       LaTeX source and PDF
data/                        LegitPhish dataset
```

## Run it

**Docker (one command):**

```bash
docker compose up --build        # first time 5-10 minutes
# Dashboard: http://localhost:4200   PHP API: http://localhost:5000/api/health   Flask: http://localhost:8000/health
docker compose ps                # three containers: phishguard-frontend, phishguard-backend, phishguard-ml
docker compose down
```

Open `http://localhost:4200`, not the `172.x.x.x` address printed in the logs: that address is
inside Docker's network and is not reachable from the browser.

**Without Docker (three terminals):**

```bash
# terminal 1: Flask ML service on port 8000
pip install -r ml-service/requirements.txt
cd ml-service && python app.py

# terminal 2: PHP API on port 5000 (calls Flask on localhost:8000)
php -S localhost:5000 -t backend/public backend/public/index.php

# terminal 3: Angular on port 4200 (calls the API on port 5000, so CORS is used)
cd frontend && npm ci && npm start
```

**Tests:**

```bash
php backend/tests/php/run_tests.php                 # PHP unit tests
RUN_MODEL_TESTS=1 php backend/tests/php/run_tests.php   # + real predictions (Flask must be running)
python -m pytest -q ml-service/tests ml/test_novelty_features.py
```

## Ansible

Inventory `ansible/inventory.ini` lists the three running containers; Ansible reaches them through the
Docker API, so no SSH is needed. `install_monitoring.yml` installs `curl`, `htop` and `lsof` only
where missing and verifies them; a second run reports `changed=0`.

```bash
# Linux / WSL / EC2
pip install -r ansible/requirements.txt
cd ansible && ansible-playbook -i inventory.ini install_monitoring.yml

# Windows (Ansible runs in a throw-away container, removed after the run)
docker build -t phishguard-ansible ansible
docker run --rm -v /var/run/docker.sock:/var/run/docker.sock phishguard-ansible
```

## Azure VM deployment

1. Azure portal → **Virtual machines → Create**: Ubuntu Server 24.04 LTS, size B2ats_v2 or B1s (free with
   Azure for Students), authentication **SSH public key** (download the `.pem`), user `azureuser`,
   inbound ports **SSH (22)** and **HTTP (80)**. These ports become rules of the VM's Network Security Group.
2. SSH in and run the setup script (adds 4 GB swap, installs Docker + Compose, starts the three containers):
   ```bash
   ssh -i phishguard-azure_key.pem azureuser@<public IP>
   curl -fsSL https://raw.githubusercontent.com/Sund-bit/phishing-dashboard-final-project/main/deploy/azure-vm-setup.sh | bash
   ```
   Or with Ansible: copy `ansible/inventory_azure.ini.example` to `ansible/inventory_azure.ini`, then
   `cd ansible && ansible-playbook -i inventory_azure.ini setup_ec2.yml`.
3. Open `http://<public IP>/`. Only port 80 is open to the internet; ports 5000 and 8000 stay closed by the NSG.
4. Automatic redeploys: repository variable `AZURE_VM_HOST` (public IP) and secret `AZURE_SSH_KEY`
   (contents of the `.pem`); `deploy-azure.yml` then redeploys after every green Integration E2E run on `main`.

## AWS EC2 deployment

1. Launch Ubuntu 24.04 (t3.small or larger), security group inbound: TCP 22 (your IP), TCP 80 (anywhere).
2. Either run `deploy/ec2-setup.sh` on the instance, or from your machine:
   `cp ansible/inventory_ec2.ini.example ansible/inventory_ec2.ini` (put the public IP and key), then
   `cd ansible && ansible-playbook -i inventory_ec2.ini setup_ec2.yml`.
3. Open `http://<EC2 public IP>/`.
4. Automatic redeploys: add repository variable `EC2_HOST` (and optionally `EC2_USER`) and secret
   `EC2_SSH_KEY`; `deploy-ec2.yml` then redeploys after every green Integration E2E run on `main`.

## CI/CD

| Workflow | Trigger | What it checks |
| --- | --- | --- |
| Backend CI | changes in `backend/` | PHP lint + unit tests, PHP calling a real Flask service, backend image builds and answers |
| ML Service CI | changes in `ml-service/`, `ml/` | pytest (Flask routes, model, features), ML image builds and predicts |
| Frontend CI | changes in `frontend/` | Angular production build, Nginx image builds, Nginx config valid |
| Integration E2E | every push / PR to `main` | all three containers up, exactly three running, browser path Nginx->PHP->Flask, REST + CORS, Ansible twice (idempotent) |
| CD - GitHub Pages | push to `main` | publishes the dashboard (results only; the live checker needs the backend) |
| CD - Azure VM | after a green Integration E2E on `main` | SSH to the Azure VM, `git pull`, `docker compose up -d --build`, checks the live site |
| CD - AWS EC2 | after a green Integration E2E on `main` | SSH to EC2, `git pull`, `docker compose up -d --build` |

## Research experiments

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r ml/requirements.txt
python ml/run_experiments.py      # standard benchmark, 4 models, 29 features
python ml/robustness.py           # shortcut audit + robustness benchmark (D0-D4)
python ml/extended.py             # PhiUSIIL, D5/D6, SHAP, seeds, Wilcoxon (needs PhiUSIIL csv in data/)
python ml/export_model.py         # exports the D6 model into ml-service/model/
```

## Main novelty: shortcut audit and robustness

### R1. Shortcut audit (`robust_shortcut_audit.csv`)

| Attribute | % of phishing | % of legitimate | Accuracy using only this attribute |
|---|---|---|---|
| Uses HTTPS | 5.65 | 99.99 | 96.50 |
| Starts with `www.` | 0.53 | 99.24 | 99.39 |
| Has a path (not a homepage) | 99.49 | 1.05 | 99.29 |
| Path completely empty (no `/`) | 0.00 | 98.82 | 99.55 |
| Raw IP host | 78.62 | 0.00 | 86.52 |
| HTTPS + www + path (3 yes/no rules) | | | **99.58** |

Three yes/no rules about the URL's format reach 99.58 %, without looking at the website name at all.

### R2. Robustness benchmark (built only from test-set URLs)

| Test | What changes | Example |
|---|---|---|
| P1 | Free HTTPS | `https://123.190.79.28:46286/bin.sh` |
| P2 | Registered domain instead of an IP (attacker names from unseen test phishing) | `http://tqshoes.com/bin.sh` |
| P3 | Bare homepage, formatted exactly like legitimate URLs (no `/`) | `http://123.190.79.28:46286` |
| P4 | HTTPS + domain + www | `https://www.limacamposadv.pm/bin.sh` |
| P5 | Full mimicry (P4 + bare homepage) | `https://www.djtool-for-spotify.org` |
| L1 | Legitimate inner page (templates and words never used in training) | `https://www.greekislandhouse.com/questions/429336/library-museum` |
| L2 | Legitimate site over plain HTTP | `http://www.greekislandhouse.com` |
| L3 | Legitimate site without www | `https://greekislandhouse.com` |
| L4 | Inner page over HTTP | `http://www.greekislandhouse.com/help/museum` |

Every model's decision threshold is set on a held-out validation set so that **1 %** of clean
legitimate URLs are flagged. All defences are therefore compared at the same false-alarm budget.

### R3. Defences

* **D0 Standard:** 16 original features, clean data.
* **D1:** D0 + 29 suspicious-domain features.
* **D2 Domain-only view:** the host name only (ignores HTTPS and the path).
* **D3 Format-randomised training (FRT):** the same random scheme / www / path changes are applied to
  *both* classes (phishing additionally moves from an IP to a registered domain), so the format carries
  no label information. Only training URLs and training vocabularies are used.
* **D4 Pure FRT:** FRT + 29 suspicious-domain features.

### Results (full data, test set, 1 % false-alarm budget)

RBA = robust balanced accuracy = mean of (average detection under attack, 100 − average false alarm on variations).

| Model | Strategy | Clean F1 % | Avg detection under attack % | Worst-case detection % | Avg false alarm on variations % | RBA % | Robust AUC % | Mimicry AUC % |
|---|---|---|---|---|---|---|---|---|
| Random Forest | D0 Standard (16 features) | 99.69 | 81.9 | 11.9 | 95.60 | **43.2** | 67.3 | 22.3 |
| Gradient Boosting | D0 Standard (16 features) | 99.69 | 78.9 | 0.0 | 76.86 | **51.0** | 69.7 | 25.7 |
| XGBoost | D0 Standard (16 features) | 99.71 | 80.3 | 9.6 | 68.52 | **55.9** | 68.9 | 30.5 |
| LightGBM | D0 Standard (16 features) | 99.73 | 81.4 | 9.6 | 90.28 | **45.5** | 69.6 | 25.2 |
| Random Forest | D1 + Suspicious-domain features | 99.72 | 83.5 | 18.1 | 95.82 | **43.9** | 69.1 | 24.9 |
| Gradient Boosting | D1 + Suspicious-domain features | 99.73 | 79.5 | 2.4 | 76.57 | **51.4** | 70.0 | 29.1 |
| XGBoost | D1 + Suspicious-domain features | 99.76 | 82.3 | 18.1 | 79.70 | **51.3** | 68.8 | 32.2 |
| LightGBM | D1 + Suspicious-domain features | 99.71 | 82.0 | 13.4 | 95.39 | **43.3** | 70.0 | 25.5 |
| Random Forest | D2 Domain-only view | 98.52 | 52.9 | 22.9 | 1.39 | **75.8** | 83.7 | 72.9 |
| Gradient Boosting | D2 Domain-only view | 97.78 | 55.7 | 28.3 | 0.62 | **77.5** | 85.3 | 76.0 |
| XGBoost | D2 Domain-only view | 98.44 | 57.9 | 30.9 | 1.24 | **78.3** | 84.5 | 74.2 |
| LightGBM | D2 Domain-only view | 98.49 | 57.9 | 30.9 | 1.38 | **78.3** | 83.5 | 72.6 |
| Random Forest | D3 Format-randomised training (16) | 94.77 | 68.6 | 25.4 | 0.45 | **84.1** | 96.0 | 77.0 |
| Gradient Boosting | D3 Format-randomised training (16) | 97.15 | 76.2 | 28.2 | 0.37 | **87.9** | 96.7 | 80.8 |
| XGBoost | D3 Format-randomised training (16) | 98.50 | 80.4 | 35.4 | 0.51 | **90.0** | 97.0 | 78.8 |
| LightGBM | D3 Format-randomised training (16) | 98.51 | 80.4 | 35.1 | 0.40 | **90.0** | 97.0 | 78.7 |
| Random Forest | D4 Pure FRT + suspicious-domain | 96.18 | 69.9 | 29.4 | 0.45 | **84.7** | 96.5 | 79.2 |
| Gradient Boosting | D4 Pure FRT + suspicious-domain | 98.03 | 82.0 | 38.4 | 0.62 | **90.7** | 97.1 | 80.5 |
| XGBoost | D4 Pure FRT + suspicious-domain | 99.09 | 85.7 | 43.3 | 0.77 | **92.5** | 97.5 | 80.9 |
| LightGBM | D4 Pure FRT + suspicious-domain | 99.11 | 85.0 | 41.0 | 0.58 | **92.2** | 97.5 | 80.9 |

**Findings**

1. The standard models (D0) flag 69–96 % of normal legitimate page variations as phishing. They detect
   only 0–12 % of fully disguised phishing. A Mimicry AUC of 22–30 % means disguised phishing looks *more*
   legitimate to them than real legitimate pages do.
2. The 29 suspicious-domain features alone (D1) do not fix this, because the shortcuts dominate.
3. The domain-only view (D2) removes false alarms but misses most attacks.
4. Format-randomised training (D3) raises RBA to 84–90 % and robust AUC to 96–97 %.
5. **Proposed D4** is the best strategy for all four models (RBA 84.7–92.5 %, false alarms 0.45–0.77 %).
   Once the shortcuts are removed, the suspicious-domain features add +0.7 to +2.8 RBA points over D3.
   XGBoost (a new model) is the most robust.
6. Fully disguised phishing (P5) is still the hardest case (29–43 % detection at a 1 % false-alarm
   budget). A lexical URL alone cannot settle it; it needs page content, domain age or reputation (future work).

Figure for the paper: `frontend/public/research-data/figures/robustness_heatmap.png`.

## Extended validation for publication (`ml/extended.py`, `ml/char_cnn.py`)

Second dataset: **PhiUSIIL** (Prasad & Chandra, *Computers & Security*, 2024),
https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset, saved as
`data/PhiUSIIL_Phishing_URL_Dataset.csv`. 36,935 of its URLs also appear in LegitPhish and were
removed, leaving 198,435 URLs (100,520 phishing / 97,915 legitimate). PhiUSIIL is never used for
training or threshold tuning.

```bash
python ml/extended.py --part x2                    # X1 audit + X2 cross-dataset + X3 SHAP (~25 min)
python ml/extended.py --part seeds --seeds 1 2     # X5 extra seeds + significance tests (~60 min)
python ml/char_cnn.py                              # X4 character-level CNN (~30 min)
```

**X1. The shortcut exists in both public datasets.** PhiUSIIL's legitimate URLs are also 100 % HTTPS,
100 % `www.` and 100 % bare homepages. Three yes/no format rules reach 99.44 % on PhiUSIIL (LegitPhish: 99.58 %).

**X2. Cross-dataset testing does not reveal the shortcut.** Because both datasets share it, the standard
model still scores 99.4–99.8 % AUC on PhiUSIIL. Removing the shortcut completely (pure FRT, D4) gives
the best synthetic robustness but drops PhiUSIIL AUC to about 79 %. **Mixed FRT (D6, proposed):** clean
URLs plus two randomised copies of each, with the 29 suspicious-domain features. It keeps both.

| Model | Strategy | Clean F1 % | Robust balanced acc. % | PhiUSIIL AUC % | Format-matched AUC % (real) |
|---|---|---|---|---|---|
| XGBoost | D0 Standard | 99.71 | 55.9 | 99.65 | 85.3 |
| XGBoost | D4 Pure FRT | 99.09 | 92.5 | 79.06 | 78.2 |
| XGBoost | **D6 Mixed FRT (proposed)** | 99.55 | **90.8** | **92.30** | 83.9 |
| Gradient Boosting | D0 Standard | 99.69 | 51.0 | 99.69 | 83.8 |
| Gradient Boosting | **D6 Mixed FRT (proposed)** | 99.22 | **91.2** | **93.78** | 85.4 |

"Format-matched" uses only the 1,052 **real** PhiUSIIL phishing URLs written exactly like legitimate ones
(HTTPS + www + homepage), against the legitimate URLs, so no format cue can help. All strategies stay at
or below 87 % there. This is the hard limit of URL-only detection, and the reason page content or domain
age is future work.

**X3. Explanation (TreeSHAP, XGBoost, PhiUSIIL).** The standard model takes 89 % of its decision from
format / structure features. The proposed model takes 40 % from them and 45 % from the suspicious-domain
features (`figures/x3_shap_xgboost.png`).

**X4. Character-level CNN on the raw URL.** The shortcut is not specific to tree models:

| Char-CNN | Clean F1 % | Robust balanced acc. % | PhiUSIIL AUC % |
|---|---|---|---|
| Standard training | 99.73 | 41.6 | 99.83 |
| Pure FRT | 99.06 | 91.6 | 83.25 |
| **Mixed FRT (proposed)** | 99.55 | **91.7** | **92.54** |

**X5. Repeated runs and significance.** Seeds 42, 1 and 2 × 4 models = 12 pairs, tested with the Wilcoxon
signed-rank test (`x5_significance.csv`):
* **D6 vs D0:** robust balanced accuracy +41.0 points (12 / 12 pairs, p < 0.001). The cost is clean F1 −0.30
  and PhiUSIIL AUC −6.6. PhiUSIIL shares the shortcut, so this drop is the shortcut no longer being used.
* **D6 vs D4:** about the same robustness (+1.4, not significant), but PhiUSIIL AUC +14.9 and
  F1 +21.8 (12 / 12, p < 0.001). Mixed FRT is clearly better than pure FRT.
* **D1 vs D0 (the 29 features):** format-matched real-data AUC +2.4 (12 / 12, p < 0.001). The features
  help on real phishing that copies the legitimate format.

## Experiments

| ID | Experiment | Output file |
|----|-----------|-------------|
| E1 + E2 | 4 models, original 16 features, stratified 80/20 | `main_four_models.csv` |
| E3 | Original vs enhanced features (stratified and domain-grouped 80/20) | `novelty_original_vs_enhanced.csv` |
| E4 | Feature-family ablation (IP, LOGIN, SUBDOM, BRAND, HOSTING, OBFUSC, RISK) | `novelty_family_ablation.csv` |
| E5 | Domain-grouped split (no domain in both train and test) | inside `all_results.csv` |
| E6 | 5-fold stratified CV on the training set (mean ± std) | `cv5_train_results.csv` |
| E7 | Low-data learning curve (0.5 % to 100 % of training data) | `novelty_learning_curve.csv` |
| E8 | Detection rate per phishing attack type | `novelty_attack_category_recall.csv` |
| E9 | **IP-free hard benchmark** (all raw-IP URLs removed) | `novelty_ip_free_benchmark.csv` |
| extra | 10 classifiers, original vs enhanced | `all_classifiers.csv` |
| extra | Statistics of each novel feature by class | `novel_feature_statistics.csv` |

## Main results (test set, stratified 80/20, original features)

| Model | Role | Accuracy % | Precision % | Recall % | F1 % | ROC-AUC % | FN | FP |
|---|---|---|---|---|---|---|---|---|
| Random Forest | Reference-paper model | 99.95 | 99.92 | 99.99 | 99.96 | 99.993 | 1 | 10 |
| Gradient Boosting | Reference-paper model | 99.95 | 99.95 | 99.97 | 99.96 | 99.999 | 4 | 6 |
| XGBoost | New model (this work) | 99.96 | 99.94 | 99.99 | 99.96 | 99.999 | 1 | 8 |
| LightGBM | New model (this work) | 99.96 | 99.94 | 99.98 | 99.96 | 99.999 | 2 | 7 |

## Supporting analysis: IP-free benchmark

77 % of LegitPhish phishing URLs use a raw IP host (most are URLHaus malware-distribution links), so on
the full dataset every model is above 99.9 % and new features can add little. With every IP-host URL
removed, 51,977 domain-based URLs remain (14,597 phishing / 37,380 legitimate):

| Split | Model | F1 % original | F1 % enhanced | Errors original | Errors enhanced | Change |
|---|---|---|---|---|---|---|
| Stratified 80/20 | Random Forest | 99.829 | 99.846 | 10.0 | 9.0 | −10.0 % |
| Stratified 80/20 | Gradient Boosting | 99.795 | 99.863 | 12.0 | 8.0 | −33.3 % |
| Stratified 80/20 | XGBoost | 99.812 | 99.846 | 11.0 | 9.0 | −18.2 % |
| Stratified 80/20 | LightGBM | 99.795 | 99.846 | 12.0 | 9.0 | −25.0 % |
| Stratified 80/20 | Logistic Regression | 98.774 | 99.640 | 71.0 | 21.0 | −70.4 % |
| Domain-grouped 5-fold | Random Forest | 99.324 | 99.138 | 39.8 | 51.0 | +28.1 % |
| Domain-grouped 5-fold | Gradient Boosting | 99.367 | 99.559 | 37.2 | 25.8 | −30.6 % |
| Domain-grouped 5-fold | XGBoost | 99.408 | 99.446 | 34.8 | 32.6 | −6.3 % |
| Domain-grouped 5-fold | LightGBM | 99.394 | 99.522 | 35.6 | 28.0 | −21.3 % |
| Domain-grouped 5-fold | Logistic Regression | 98.471 | 99.326 | 89.0 | 39.4 | −55.7 % |

The enhanced features reduce errors for most models. The exception is Random Forest under domain-grouped
CV, where false positives rise. Report this case in the paper as it is.

## Limitations
* The robustness benchmark is generated by code from real test URLs. Real attacker campaigns
  should be used to confirm it, e.g. a second dataset such as PhiUSIIL (cross-dataset test).
* The full run uses a single seed. Repeating it with other seeds gives mean ± std.
* The original features are re-computed from the URL with a re-implementation of the LegitPhish extractor.
  It matches the published values 99.94 % of the time (`robust_feature_reimplementation_check.csv`).

* The full dataset is close to ceiling, so differences between models are a handful of URLs.
* The legitimate class is mostly bare home pages (`https://www.example.com`) from Wikipedia and Stack Overflow
  references, which makes structural features unusually strong.
* The brand list and keyword lists are heuristic seeds. They should be validated on another dataset
  (for example PhiUSIIL) before any claim of generalisation.
