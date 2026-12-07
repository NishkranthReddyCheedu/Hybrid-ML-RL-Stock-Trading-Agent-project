# Read-only dashboard image (no training stack, no credentials).
#   docker build -t hybrid-trader-app .
#   docker run --rm -p 8501:8501 hybrid-trader-app
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PORT=8501
WORKDIR /srv

# Generous network timeouts for slow/proxied networks (exposed to RUN as env vars)
ARG PIP_DEFAULT_TIMEOUT=120
ARG PIP_RETRIES=10
COPY app/requirements.txt app/requirements.txt
RUN pip install -r app/requirements.txt

COPY app/ app/
RUN useradd --create-home appuser
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/_stcore/health')"
CMD ["sh", "-c", "streamlit run app/streamlit_app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true --browser.gatherUsageStats=false"]
