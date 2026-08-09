from fastapi import FastAPI

app = FastAPI()


@app.get("/")
def home():
    return {"message": "FastAPI funciona"}


@app.get("/health")
def health():
    return {"status": "ok"}
