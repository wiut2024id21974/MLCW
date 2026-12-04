# Reproducible image of the Streamlit app.
# The app reads only artifacts saved by the notebook (sample, fitted model, metrics, figures),
# so the raw OpenFEMA data is not needed inside the image.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
RUN pip install --no-cache-dir uv==0.13.10

WORKDIR /app
# 1. Exact locked dependency versions (cached layer, rebuilt only when the lock changes)
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project

# 2. Project code and the notebook's artifacts
COPY src ./src
COPY app ./app
COPY .streamlit ./.streamlit
COPY data/processed ./data/processed
COPY models ./models
COPY results ./results
RUN uv sync --frozen

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["uv", "run", "python", "-m", "streamlit", "run", "app/Home.py", "--server.address=0.0.0.0", "--server.port=8501"]
