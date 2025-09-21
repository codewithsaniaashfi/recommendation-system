
#!/usr/bin/env python3
#!/usr/bin/env python3
"""
candidate_recommender.py

Usage:
    python candidate_recommender.py "<job requirement>"

This script:
- Loads candidates from `record_with_mock_experience.json`.
- Uses OpenAI LLM (via OpenRouter or OpenAI) to score each candidate.
- Prints the top 5 most suitable candidates ranked by score.
"""

import json
import sys
import os
import time
import re
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI, APIError

# --------------------------------------------------------------------------- #
# Setup
# --------------------------------------------------------------------------- #
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("❌ No OPENAI_API_KEY found in .env file or environment.")

# Detect provider
if api_key.startswith("sk-or-"):
    base_url = "https://openrouter.ai/api/v1"
    MODEL_NAME = "openai/gpt-3.5-turbo"   # OpenRouter format
    print("✅ Using OpenRouter")
else:
    base_url = "https://api.openai.com/v1"
    MODEL_NAME = "gpt-3.5-turbo"          # OpenAI format
    print("✅ Using OpenAI")

client = OpenAI(api_key=api_key, base_url=base_url)

DATA_FILE = Path(__file__).parent / "record_with_mock_experience.json"
RETRY_DELAY = 2.0
MAX_RETRIES = 3

# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #
def safe_get(record, key, default="N/A"):
    return record.get(key, default)

def read_json(file_path):
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict) and "items" in data:
                return data["items"]
            return data
    except Exception as e:
        print(f"ERROR reading JSON file: {e}")
        sys.exit(1)

def call_llm(job_req, record):
    """
    Ask the LLM to score a candidate using all fields.
    """
    system_prompt = (
        "You are an expert AI recruitment assistant. "
        "Your task is to evaluate candidates for a given job. "
        "You will receive a job requirement and complete candidate information. "
        "Return:\nSCORE: <1-10>\nREASON: <one line justification>"
    )

    user_prompt = f"""
Job Requirement:
{job_req}

Candidate Details:
- Name: {safe_get(record, 'first_name')} {safe_get(record, 'last_name')}
- Summary: {safe_get(record, 'professional_summary', safe_get(record, 'professionl_summary', ''))}
- Total Experience: {safe_get(record, 'total_exp')}
- Relevant Experience: {safe_get(record, 'relavant_exp')}
- Skills: {', '.join(safe_get(record, 'skills', []))}
- Projects: {', '.join(safe_get(record, 'projects', []))}
- Highest Education: {safe_get(record, 'highest_education_degree')}
"""

    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                model=MODEL_NAME,
                temperature=0.0,
                max_tokens=150
            )

            reply = response.choices[0].message.content.strip()
            score_line = next((l for l in reply.splitlines() if l.upper().startswith("SCORE:")), None)
            reason_line = next((l for l in reply.splitlines() if l.upper().startswith("REASON:")), None)

            if not score_line or not reason_line:
                raise ValueError(f"Invalid format:\n{reply}")

            score_match = re.search(r"SCORE:\s*(\d+)", score_line, re.IGNORECASE)
            if not score_match:
                raise ValueError(f"Score parse failed: {score_line}")
            score = int(score_match.group(1))
            reason = reason_line.split(":", 1)[1].strip()
            return score, reason

        except (APIError, ValueError) as e:
            if attempt + 1 == MAX_RETRIES:
                print(f"❌ Failed to score candidate after {MAX_RETRIES} attempts: {e}")
                return 0, "Failed to evaluate."
            print(f"⚠️ LLM call failed ({e}). Retrying in {RETRY_DELAY} sec...")
            time.sleep(RETRY_DELAY)

    return 0, "Failed to evaluate."

def rate_candidate(job_req, record):
    score, reason = call_llm(job_req, record)
    enriched = record.copy()
    enriched["ai_score"] = score
    enriched["ai_reason"] = reason
    return enriched

# --------------------------------------------------------------------------- #
# Main Pipeline
# --------------------------------------------------------------------------- #
def main(job_requirement):
    candidates = read_json(DATA_FILE)

    print(f"Evaluating {len(candidates)} candidates...\n")
    scored = []

    for idx, candidate in enumerate(candidates, 1):
        name = f"{candidate.get('first_name', '')} {candidate.get('last_name', '')}".strip()
        print(f"[{idx}/{len(candidates)}] Evaluating {name or 'Unnamed'}...")
        enriched = rate_candidate(job_requirement, candidate)
        scored.append(enriched)

    scored.sort(key=lambda x: x.get("ai_score", 0), reverse=True)
    top5 = [c for c in scored if c.get("ai_score", 0) > 0][:5]

    if not top5:
        print("No candidates with a positive score were found.")
        sys.exit(0)

    print("\n=== TOP 5 CANDIDATES ===")
    for i, cand in enumerate(top5, 1):
        print(f"\n--- Candidate {i} ---")
        print(f"Name                 : {safe_get(cand, 'first_name')} {safe_get(cand, 'last_name')}")
        print(f"Email                : {safe_get(cand, 'email')}")
        print(f"Phone                : {safe_get(cand, 'phone')}")
        print(f"AI Score             : {cand['ai_score']}/10")
        print(f"Reason               : {cand['ai_reason']}")
        print(f"Total Experience     : {safe_get(cand, 'total_exp')}")
        print(f"Relevant Experience  : {safe_get(cand, 'relavant_exp')}")
        print(f"Highest Education    : {safe_get(cand, 'highest_education_degree')}")
        print(f"Expected CTC         : {safe_get(cand, 'expected_ctc')}")
        print(f"Skills               : {', '.join(safe_get(cand, 'skills', []))}")
        print(f"Projects             : {', '.join(safe_get(cand, 'projects', []))}")
        print(f"Professional Summary : {safe_get(cand, 'professional_summary', safe_get(cand, 'professionl_summary'))}")

    print("\nDone.")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python candidate_recommender.py \"<job requirement>\"")
        sys.exit(1)

    job_description = sys.argv[1]
    main(job_description)


#run this : python candidate_recommender.py "Python developer with 3+ years of experience in Django and REST APIs" 