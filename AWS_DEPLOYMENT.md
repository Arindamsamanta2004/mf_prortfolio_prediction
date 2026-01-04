# AWS EC2 Deployment Guide

## Prerequisites
- An AWS Account.
- Basic familiarity with terminal/SSH.
- Project code on your machine or GitHub.

## Step 1: Launch EC2 Instance
1. Go to AWS Console > **EC2**.
2. Click **Launch Instance**.
3. **Name**: `MF-Portfolio-App`.
4. **OS**: Ubuntu 22.04 LTS (Free Tier eligible).
5. **Instance Type**: `t2.micro` (Free Tier) or `t2.medium` (Preferred for ML).
6. **Key Pair**: Create a new one (e.g., `mf-key.pem`) and download it.
7. **Security Group**:
   - Allow **SSH (22)** from `My IP`.
   - Allow **Custom TCP (8501)** from `Anywhere (0.0.0.0/0)` for Streamlit.
8. Launch.

## Step 2: Connect to EC2
Open your terminal where `mf-key.pem` is located:
```bash
chmod 400 mf-key.pem
ssh -i "mf-key.pem" ubuntu@<YOUR-EC2-PUBLIC-IP>
```

## Step 3: Install Docker on EC2
Run these commands inside EC2:
```bash
# Update packages
sudo apt-get update
sudo apt-get install -y docker.io

# Start Docker and enable it
sudo systemctl start docker
sudo systemctl enable docker

# Allow ubuntu user to run docker (optional, avoids sudo)
sudo usermod -aG docker $USER
# Logout and login back for group change to take effect
exit
ssh -i "mf-key.pem" ubuntu@<YOUR-EC2-PUBLIC-IP>
```

## Step 4: Transfer Code or Clone Repo
**Option A: Git (Recommended)**
```bash
git clone <YOUR-GITHUB-REPO-URL>
cd <REPO-FOLDER>
```

**Option B: SCP (Direct Upload)**
From your local machine:
```bash
scp -i "mf-key.pem" -r ./mf_prorfolio_prediction ubuntu@<EC2-IP>:~/app
```

## Step 5: Build and Run
Inside the project folder on EC2:

1. **Build the Image**:
   ```bash
   docker build -t mf-app .
   ```

2. **Run Container**:
   ```bash
   docker run -d -p 8501:8501 --restart always --name mf-container mf-app
   ```

## Step 6: Access App
Open your browser and go to:
`http://<YOUR-EC2-PUBLIC-IP>:8501`

🎉 Your App is live!
