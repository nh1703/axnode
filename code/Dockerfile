FROM python:3.14.0-slim
WORKDIR study
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY *.py design.yaml pyproject.toml ./
CMD ["python", "study.py", "--help"]
