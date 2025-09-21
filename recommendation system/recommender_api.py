import json
import os
from fastapi import FastAPI, Query
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
from fuzzywuzzy import fuzz
from typing import List

# ------------------------------
# Load env + OpenAI client
# ------------------------------
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key,
    default_headers={
        "HTTP-Referer": "http://localhost",  # change when deployed
        "X-Title": "CandidateRecommender",
    }
)

app = FastAPI(title="Candidate Recommender API")

# ------------------------------
# Utility functions (same as before)
# ------------------------------
def load_candidates(json_file):
    with open(json_file, "r") as f:
        return json.load(f)

def extract_skills_and_location(job_description):
    prompt = f"""
    Extract the required skills and location from the following job description:
    "{job_description}"

    Return a JSON object with two fields: 'skills' (an array of skills) and 'location' (a string).
    """
    response = client.chat.completions.create(
        model="openai/gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "You are a helpful AI that extracts information."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2,
        response_format={"type": "json_object"}
    )
    return json.loads(response.choices[0].message.content.strip())

def calculate_score(candidate, required_skills, job_location):
    candidate_skills = [s.lower() for s in candidate.get("skills", [])]
    current_loc = candidate.get("current_location", "").lower()
    preferred_loc = candidate.get("preferred_location", "").lower()

    # Fuzzy matching for location
    current_loc_score = fuzz.ratio(job_location.lower(), current_loc)
    preferred_loc_score = fuzz.ratio(job_location.lower(), preferred_loc)
    current_loc_match = current_loc_score >= 60
    preferred_loc_match = preferred_loc_score >= 60

    if not current_loc_match and not preferred_loc_match:
        return 0

    # Skill matching
    skill_matches = sum(1 for skill in required_skills if skill.lower() in candidate_skills)
    if skill_matches == 0:
        return 0

    experience = candidate.get("relevant_experience", candidate.get("total_experience", 0))
    exp_score = min(experience, 20)
    loc_bonus = 2 if current_loc_match else 0

    return skill_matches + exp_score + loc_bonus

def get_matching_candidates(candidates, required_skills, job_location):
    matching = []
    for cand in candidates:
        score = calculate_score(cand, required_skills, job_location)
        if score > 0:
            cand["score"] = score
            matching.append(cand)
    return matching

def get_top_candidates(candidates, top_n=10):
    candidates.sort(reverse=True, key=lambda x: x["score"])
    return candidates[:top_n]

def ai_rerank(candidates, job_description, top_n=5):
    try:
        prompt = f"""
You are a recruiter. Re-rank the following candidates for the job:
"{job_description}"

Candidates:
{json.dumps(candidates, indent=2)}

Return a JSON array of the top {top_n} candidates (preserve all fields).
"""
        response = client.chat.completions.create(
            model="openai/gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a helpful AI recruiter."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            response_format={"type": "json_object"}
        )
        parsed = json.loads(response.choices[0].message.content.strip())
        return parsed if isinstance(parsed, list) else [parsed]
    except Exception:
        return candidates[:top_n]

def recommend_candidates(job_description, json_file="record_with_mock_experience.json", top_n=5):
    extracted = extract_skills_and_location(job_description)
    required_skills = extracted.get("skills", [])
    job_location = extracted.get("location", "")

    candidates = load_candidates(json_file)
    matching = get_matching_candidates(candidates, required_skills, job_location)
    if not matching:
        return []

    top_candidates = get_top_candidates(matching, top_n=top_n)
    return ai_rerank(top_candidates, job_description, top_n=top_n)

# ------------------------------
# FastAPI Endpoints
# ------------------------------

class RecommendRequest(BaseModel):
    job_description: str
    top_n: int = 5

@app.post("/recommend")
def recommend(request: RecommendRequest):
    candidates = recommend_candidates(
        request.job_description,
        json_file="record_with_mock_experience.json",
        top_n=request.top_n
    )
    return {"candidates": candidates}
#uvicorn recommender_api:app --reload
#in browser http://127.0.0.1:8000/docs
