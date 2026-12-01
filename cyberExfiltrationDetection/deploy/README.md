# Deploying on EC2 (prototype showcase on the instance's public IP)

## 1. Launch the instance
- AMI: **Ubuntu 24.04 LTS** (or 22.04), x86_64
- Type: **t3.large (8 GB RAM) minimum**; `t3.xlarge` (16 GB) if you upload 200K+ row files or enable SHAP.
  Torch + LightGBM + SHAP need real memory; 2-4 GB instances will be OOM-killed.
- Storage: **30 GB** gp3
- Security group inbound:
  - TCP **22** (SSH) from your IP only
  - TCP **80** (HTTP) from the showcase audience's IPs (or `0.0.0.0/0` together with the password gate below)
  - Do **not** open 8501; Streamlit only listens on localhost behind nginx.
- Optional: attach an Elastic IP so the address doesn't change on stop/start.

## 2. Get the code onto the instance
```bash
ssh -i key.pem ubuntu@<EC2-public-IP>
git clone https://github.com/prashantyadavcode/cyber-exfiltration-detection.git
cd cyber-exfiltration-detection/cyberExfiltrationDetection   # the app lives in this subfolder
```
`artifacts/` (~190 MB) is tracked in git, so it comes with the clone.

## 3. Run the setup script
```bash
BASIC_AUTH_USER=demo BASIC_AUTH_PASS='pick-a-password' bash deploy/setup_ec2.sh
```
(Leave the two variables out for no password.) It installs system packages, a venv, CPU-only torch, the
requirements, a systemd service (auto-restart, starts on boot) and nginx on port 80.

## 4. Open it
`http://<EC2-public-IP>/`

## Operations
| Task | Command |
|---|---|
| Logs | `sudo journalctl -u cyber-exfil -f` |
| Restart app | `sudo systemctl restart cyber-exfil` |
| Update code | `git pull && sudo systemctl restart cyber-exfil` |
| Status | `systemctl status cyber-exfil nginx` |

## Notes
- Traffic is plain HTTP on the bare IP. For anything beyond a prototype, add a domain + HTTPS
  (`sudo apt install certbot python3-certbot-nginx && sudo certbot --nginx -d your.domain`).
- XSRF protection is enabled in the service (the local `config.toml` has it off for dev).
- Email alerts: set `SMTP_HOST/SMTP_PORT/SMTP_USER/SMTP_PASS/SMTP_FROM` via `sudo systemctl edit cyber-exfil`
  (add `[Service]` + `Environment=...` lines) rather than typing credentials in the UI.
- `scikit-learn` is pinned to 1.8.0 in `requirements.txt` because the model pickles were saved with it.
