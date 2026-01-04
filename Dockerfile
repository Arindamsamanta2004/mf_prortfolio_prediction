# Base Image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# Install dependencies (system dependencies for building might be needed for some libs)
# Update apt and install git/build-essential if needed, but for these libs slim might suffice.
# If xgboost fails, we might need libgomp1.
RUN apt-get update && apt-get install -y libgomp1 \
    && pip install --no-cache-dir -r requirements.txt \
    && rm -rf /var/lib/apt/lists/*

# Copy app code
COPY . .

# Expose Streamlit Port
EXPOSE 8501

# Run the app
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
