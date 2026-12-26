FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

RUN groupadd --system streamlit && \
    useradd --system --gid streamlit --create-home streamlit

COPY frontend/requirements.txt /app/frontend/requirements.txt
RUN python -m pip install --upgrade pip && \
    python -m pip install -r /app/frontend/requirements.txt

COPY frontend/app.py /app/frontend/app.py

RUN chown -R streamlit:streamlit /app
USER streamlit

EXPOSE 8501

CMD ["streamlit", "run", "frontend/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
