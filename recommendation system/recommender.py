import json
import os
import sys
from openai import OpenAI
from dotenv import load_dotenv
from fuzzywuzzy import fuzz

# -----------------------------
# 🔑 Setup
# -----------------------------
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key,
    default_headers={
        "HTTP-Referer": "http://localhost",
        "X-Title": "CandidateRecommender",
    }
)

# -----------------------------
# 📍 Location normalization
# -----------------------------
CITY_ALIASES = {
    "bangalore": "bengaluru",
    "bengaluru": "bengaluru",
    "bombay": "mumbai",
    "mumbai": "mumbai",
    "delhi": "delhi",
    "new delhi": "delhi",
    "madras": "chennai",
    "chennai": "chennai",
    "calcutta": "kolkata",
    "kolkata": "kolkata",
    "pune": "pune",
    "hydrabad": "hyderabad",   # common typo
    "hyderabad": "hyderabad",
    "ahmedabad": "ahmedabad",
    # ✅ Add more aliases as needed (India + global)
}

def normalize_city(city: str) -> str:
    """Normalize city names using alias dictionary."""
    if not city:
        return ""
    city = city.strip().lower()
    return CITY_ALIASES.get(city, city)

def locations_match(job_location: str, candidate_location: str) -> bool:
    """Check if candidate location matches job location (safe alias + fuzzy)."""
    if not job_location or not candidate_location:
        return False

    norm_job = normalize_city(job_location)
    norm_candidate = normalize_city(candidate_location)

    # ✅ Exact/alias match
    if norm_job == norm_candidate:
        return True

    # ✅ Fuzzy only for short edit typos (avoid Hyderabad ≈ Ahmedabad)
    if abs(len(norm_job) - len(norm_candidate)) <= 2:
        return fuzz.ratio(norm_job, norm_candidate) >= 90

    return False

# -----------------------------
# 📂 Load & Extract
# -----------------------------
def load_candidates(json_file):
    with open(json_file, "r") as f:
        return json.load(f)

def extract_skills_and_location(job_description):
    prompt = f"""
    Extract the required skills and location from the following job description:
    "{job_description}"

    Return a JSON object with two fields: 
    - 'skills' (an array of skills)
    - 'location' (a string)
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

# -----------------------------
# 🏅 Scoring
# -----------------------------
def calculate_score(candidate, required_skills, job_location):
    candidate_skills = [s.lower() for s in candidate.get("skills", [])]
    current_loc = candidate.get("current_location", "").lower()
    preferred_loc = candidate.get("preferred_location", "").lower()

    current_loc_match = locations_match(job_location, current_loc)
    preferred_loc_match = locations_match(job_location, preferred_loc)

    if not current_loc_match and not preferred_loc_match:
        return 0

    skill_matches = sum(1 for skill in required_skills if skill.lower() in candidate_skills)
    if skill_matches == 0:
        return 0

    skill_score = skill_matches
    experience = candidate.get("relevant_experience", candidate.get("total_experience", 0))
    exp_score = min(experience, 20)
    loc_bonus = 2 if current_loc_match else 0

    return skill_score + exp_score + loc_bonus

# -----------------------------
# 🤖 AI Re-ranking
# -----------------------------
def ai_rerank(candidates, job_description, job_location, top_n=5):
    try:
        print(f"Candidates passed to AI for re-ranking: {len(candidates)}")

        prompt = f"""
You are a technical recruiter. Re-rank the following candidates for the job:
"{job_description}"

Candidates:
{json.dumps(candidates, indent=2)}

Return a valid JSON array of the top {top_n} candidates, preserving all original fields.
⚠️ IMPORTANT: Only include candidates whose current_location or preferred_location 
matches the job city (consider aliases like Bangalore=Bengaluru, Bombay=Mumbai).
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

        if isinstance(parsed, dict) and "candidates" in parsed:
            final_candidates = parsed["candidates"]
        elif isinstance(parsed, list):
            final_candidates = parsed
        else:
            final_candidates = [parsed]

        clean = []
        for c in final_candidates:
            if isinstance(c, dict):
                normalized = {k.lower(): v for k, v in c.items()}
                if "score" not in normalized:
                    normalized["score"] = 0
                # ✅ Double-check location rule
                if locations_match(job_location, normalized.get("current_location", "")) or \
                   locations_match(job_location, normalized.get("preferred_location", "")):
                    clean.append(normalized)
        return clean[:top_n] if clean else candidates[:top_n]

    except Exception as e:
        print(f"⚠ AI re-ranking failed: {e}. Using local scoring only.")
        return candidates[:top_n]

# -----------------------------
# 🚀 Main
# -----------------------------
def main():
    if len(sys.argv) < 4:
        print("Usage: python recommender.py '<job_description>' candidates.json top_n")
        sys.exit(1)

    job_description = sys.argv[1]
    json_file = sys.argv[2]
    number_of_candidates = int(sys.argv[3])

    # Load candidates
    candidates = load_candidates(json_file)

    # Extract job info
    extracted_info = extract_skills_and_location(job_description)
    required_skills = extracted_info.get("skills", [])
    job_location = extracted_info.get("location", "")

    # Score candidates
    matching_candidates = []
    for candidate in candidates:
        score = calculate_score(candidate, required_skills, job_location)
        if score > 0:
            candidate['score'] = score
            matching_candidates.append(candidate)

    # AI re-rank
    top_candidates = ai_rerank(matching_candidates, job_description, job_location, top_n=number_of_candidates)

    # Print results
    if not top_candidates:
        print(f"\n📋 No candidates found for: \"{job_description}\"\n")
        return

    print(f"\n📋 Top {len(top_candidates)} Candidates for: \"{job_description}\"\n")
    for i, cand in enumerate(top_candidates, 1):
        print(f"#{i}. {cand.get('name', 'N/A')} — Score: {cand.get('score', 'N/A')}")
        print(f"    Email: {cand.get('email', 'N/A')}")
        print(f"    Phone: {cand.get('phone', 'N/A')}")
        print(f"    Skills: {cand.get('skills', 'N/A')}")
        print(f"    Total Experience: {cand.get('total_experience', 'N/A')} years")
        print(f"    Current Location: {cand.get('current_location', 'N/A')}")
        print(f"    Preferred Location: {cand.get('preferred_location', 'N/A')}")
        print(f"    Summary: {cand.get('professional_summary', 'N/A')}\n")

if __name__ == "__main__":
    main()
