# Dual-KG Grounding Demo

Local research demo for aligning SAE features with a sepsis-focused medical knowledge graph.

## Run

Backend:

```bash
cd backend
pip install -r requirements.txt
python main.py
```

Frontend:

```bash
cd frontend
yarn install
yarn dev
```

Open `http://localhost:5173`.

## Notes

- The backend uses a **hardcoded demo response** to isolate grounding measurement from generation.
- `backend/data/mock_features.json` provides deterministic SAE features for demo mode.
- `backend/data/domain_kg.json` is the domain knowledge graph; expand it to ~200 nodes with verified ontology codes for the paper submission.
