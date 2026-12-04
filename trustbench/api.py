"""Optional read-only REST service for the generated benchmark."""
import json
from pathlib import Path
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse
ROOT=Path(__file__).resolve().parents[1]; SITE=ROOT/'site'
app=FastAPI(title='TrustBench AI',version='0.1.0',description='Read-only API for measured benchmark results. Run the CLI to train new experiments.')

def report():
    if not (SITE/'results.json').is_file(): raise HTTPException(503,'Run python -m trustbench.benchmark first')
    return json.loads((SITE/'results.json').read_text(encoding='utf-8'))

@app.get('/api/health')
def health(): return {'status':'ok','report_available':(SITE/'results.json').is_file()}

@app.get('/api/results')
def results(): return report()

@app.get('/api/datasets')
def datasets(): return [{k:d[k] for k in ('id','name','n_samples','n_features','unit','description')} for d in report()['datasets']]

@app.get('/api/datasets/{dataset_id}')
def dataset(dataset_id:str):
    for d in report()['datasets']:
        if d['id']==dataset_id:return d
    raise HTTPException(404,'Dataset not found')

@app.get('/',include_in_schema=False)
def index():
    if not (SITE/'index.html').is_file(): raise HTTPException(503,'Run python -m trustbench.build_site first')
    return FileResponse(SITE/'index.html',media_type='text/html')
