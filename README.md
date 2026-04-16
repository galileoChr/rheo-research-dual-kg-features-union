# Dual-KG Mechanistic Explainability Demo

Local web app that aligns SAE features from Neuronpedia with a sepsis-focused Domain KG to measure grounding and coherence.

## Run

Backend:

```bash
cd backend
pip install -r requirements.txt
# Mock mode
python main.py --mock
# Or with uvicorn + env var
# DUAL_KG_MOCK=1 uvicorn main:app --reload --port 8000
```

Frontend:

```bash
cd frontend
yarn install
yarn dev
```

Open `http://localhost:5173`.

## Notes

- The backend defaults to mock Neuronpedia data if the API is unreachable. Use `--mock` or `DUAL_KG_MOCK=1` to force mock mode.
- `backend/data/domain_kg.json` is currently a **seed KG** with placeholder `ontology_code` fields. For the paper, it should be expanded to ~150-200 nodes with verified SNOMED/ICD-10 codes and real drug entities.
