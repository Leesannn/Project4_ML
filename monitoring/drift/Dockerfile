FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DO_NOT_TRACK=1
WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY config.yaml prepare_reference.py check_drift.py ./

USER 10001:10001
ENTRYPOINT ["python", "check_drift.py"]
