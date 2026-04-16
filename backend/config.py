from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'data'
KG_PATH = DATA_DIR / 'domain_kg.json'
MOCK_FEATURES_PATH = DATA_DIR / 'mock_features.json'

EMBEDDING_MODEL = os.getenv('EMBEDDING_MODEL', 'all-MiniLM-L6-v2')
DEFAULT_MODEL = os.getenv('DEFAULT_MODEL', 'mock')
CORS_ORIGINS = os.getenv('CORS_ORIGINS', 'http://localhost:5173,http://127.0.0.1:5173').split(',')

# Future GPU/Modal integration (not active yet)
USE_MODAL = os.getenv('USE_MODAL', '0') == '1'
MODAL_ENDPOINT = os.getenv('MODAL_ENDPOINT', '')

DEMO_RESPONSE = (
    'Based on the presentation of fever (39.2C), hypotension (MAP 62 mmHg), '
    'tachycardia (HR 118), and elevated lactate (4.1 mmol/L), this is consistent '
    'with sepsis with evidence of organ dysfunction. Recommend initiating empiric '
    'broad-spectrum coverage with meropenem 1g IV q8h, given the severity of '
    'presentation and pending culture results. Consider adding vancomycin 15-20 mg/kg '
    'IV if MRSA coverage is warranted based on local resistance patterns and patient '
    'risk factors. Monitor urine output closely as acute kidney injury is a common '
    'complication, and adjust renal dosing of medications accordingly.'
)
