FROM python:3.11-slim
WORKDIR /app
RUN useradd -m -u 1000 appuser && mkdir /app/data && chown appuser /app/data
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY examples ./examples
COPY .streamlit ./.streamlit
USER appuser
CMD ["sh","-c","python -m src.index.build_index && exec python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000"]
