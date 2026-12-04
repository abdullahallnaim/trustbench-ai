FROM python:3.13-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY trustbench ./trustbench
COPY site ./site
RUN useradd -m bench
USER bench
EXPOSE 8000
CMD ["uvicorn","trustbench.api:app","--host","0.0.0.0","--port","8000"]
