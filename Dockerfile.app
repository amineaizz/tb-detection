FROM python:3.12-slim

WORKDIR /app

# Bibliotheques systeme demandees par OpenCV (utilise par le pipeline)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# PyTorch version CPU (beaucoup plus legere que la version GPU)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY app/ app/
COPY src/ src/
COPY docs/ docs/

# Les poids (models/) sont montes en volume par docker-compose.yml

EXPOSE 8501
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
