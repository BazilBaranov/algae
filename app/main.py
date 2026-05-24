# app/main.py

from pathlib import Path
from datetime import datetime
from uuid import uuid4
import shutil

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .inference import run_inference_on_dataset


app = FastAPI(
    title="Algae Inference API",
    description="YOLO + ResNet inference service for algae image datasets",
    version="0.1.0",
)


BASE_DIR = Path(__file__).resolve().parent.parent
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"

UPLOADS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)


ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
}


@app.get("/", response_class=HTMLResponse)
def index():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>Algae Inference</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                margin: 40px;
                max-width: 800px;
            }
            .box {
                border: 1px solid #ddd;
                padding: 24px;
                border-radius: 12px;
            }
            button {
                margin-top: 16px;
                padding: 10px 18px;
                font-size: 16px;
                cursor: pointer;
            }
            input {
                margin-top: 12px;
            }
            code {
                background: #eee;
                padding: 2px 5px;
                border-radius: 4px;
            }
        </style>
    </head>
    <body>
        <h1>Algae Inference</h1>

        <div class="box">
            <h2>Upload images</h2>

            <form action="/infer" method="post" enctype="multipart/form-data">
                <input
                    type="file"
                    name="files"
                    multiple
                    accept=".jpg,.jpeg,.png,.bmp,.tif,.tiff"
                >
                <br>
                <button type="submit">Run inference</button>
            </form>
        </div>

        <p>
            API endpoint: <code>POST /infer</code>
        </p>
    </body>
    </html>
    """


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/infer")
async def infer(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]

    input_dir = UPLOADS_DIR / run_id
    output_dir = OUTPUTS_DIR / run_id

    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_files = []

    try:
        for file in files:
            filename = Path(file.filename).name
            suffix = Path(filename).suffix.lower()

            if suffix not in ALLOWED_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file extension: {suffix}. File: {filename}",
                )

            dst_path = input_dir / filename

            with dst_path.open("wb") as buffer:
                shutil.copyfileobj(file.file, buffer)

            saved_files.append(str(dst_path))

        result = run_inference_on_dataset(
            input_dir=input_dir,
            output_dir=output_dir,
        )

        response = {
            "run_id": run_id,
            "uploaded_files": len(saved_files),
            "output_dir": str(output_dir),
            "result": result,
            "links": {
                "results_csv": f"/results/{run_id}/results.csv",
                "summary_json": f"/results/{run_id}/summary.json",
            },
        }

        return JSONResponse(response)

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {type(e).__name__}: {e}",
        )


@app.get("/results/{run_id}/results.csv")
def download_results_csv(run_id: str):
    results_path = OUTPUTS_DIR / run_id / "results.csv"

    if not results_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"results.csv not found for run_id={run_id}",
        )

    return FileResponse(
        path=results_path,
        media_type="text/csv",
        filename=f"{run_id}_results.csv",
    )


@app.get("/results/{run_id}/summary.json")
def download_summary_json(run_id: str):
    summary_path = OUTPUTS_DIR / run_id / "summary.json"

    if not summary_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"summary.json not found for run_id={run_id}",
        )

    return FileResponse(
        path=summary_path,
        media_type="app/json",
        filename=f"{run_id}_summary.json",
    )


@app.get("/runs")
def list_runs():
    runs = []

    for run_dir in sorted(OUTPUTS_DIR.iterdir(), reverse=True):
        if not run_dir.is_dir():
            continue

        runs.append(
            {
                "run_id": run_dir.name,
                "results_csv_exists": (run_dir / "results.csv").exists(),
                "summary_json_exists": (run_dir / "summary.json").exists(),
                "links": {
                    "results_csv": f"/results/{run_dir.name}/results.csv",
                    "summary_json": f"/results/{run_dir.name}/summary.json",
                },
            }
        )

    return {"runs": runs}
