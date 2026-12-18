FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

RUN python -m pip install --no-cache-dir httpx==0.28.1 numpy==2.5.4 pandas==2.2.3
COPY tools/replay.py tools/replay.py

USER 10001:10001
ENTRYPOINT ["python", "-m", "tools.replay"]
