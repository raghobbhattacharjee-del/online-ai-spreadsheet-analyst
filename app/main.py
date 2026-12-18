
import os
import io
import json
import secrets

import pandas as pd
from fastapi import FastAPI, UploadFile, File, Form, Header, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI

app = FastAPI(title="Online AI Spreadsheet Analyst")

APP_TOKEN = os.getenv("APP_TOKEN", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None


def authenticate(token):
    if not APP_TOKEN or not token or not secrets.compare_digest(token, APP_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid app token")


def read_spreadsheet(filename, content):
    name = filename.lower()

    if name.endswith(".csv"):
        return pd.read_csv(io.BytesIO(content))

    if name.endswith((".xlsx", ".xlsm")):
        return pd.read_excel(io.BytesIO(content))

    raise HTTPException(
        status_code=400,
        detail="Only CSV, XLSX and XLSM files are supported."
    )


def profile_dataframe(df):
    preview = df.head(30).replace({float("nan"): None}).to_dict(orient="records")

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": list(df.columns),
        "missing_values": df.isna().sum().to_dict(),
        "data_types": df.dtypes.astype(str).to_dict(),
        "numeric_summary": df.describe().replace(
            {float("nan"): None}
        ).to_dict(),
        "preview": preview
    }


@app.get("/health")
def health():
    return {"status": "online"}


@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    question: str = Form("Analyze this spreadsheet and provide useful insights."),
    x_app_token: str = Header(default="")
):
    authenticate(x_app_token)

    content = await file.read()

    if len(content) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File limit is 15 MB.")

    df = read_spreadsheet(file.filename or "", content)

    if df.empty:
        raise HTTPException(status_code=400, detail="Spreadsheet is empty.")

    profile = profile_dataframe(df)

    if not client:
        raise HTTPException(status_code=503, detail="OpenAI API key is not configured.")

    prompt = f"""
You are an expert spreadsheet analyst.
Analyze the spreadsheet profile below.

User question: {question}

Spreadsheet profile:
{json.dumps(profile, default=str)}

Give:
1. Executive summary
2. Important trends and patterns
3. Data quality issues
4. Useful calculations and insights
5. Actionable recommendations

Be accurate. Do not invent information.
"""

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise professional data analyst."
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0.2
        )
        result = response.choices[0].message.content

    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"AI request failed: {str(exc)}")

    return {
        "filename": file.filename,
        "statistics": {
            "rows": len(df),
            "columns": len(df.columns)
        },
        "analysis": result
    }
from fastapi.responses import FileResponse

@app.get("/")
def dashboard():
    return FileResponse("app/static/index.html")
