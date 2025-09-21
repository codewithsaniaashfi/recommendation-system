import json
import os
import sys
from openai import OpenAI
from dotenv import load_dotenv
from fuzzywuzzy import fuzz

# Load .env
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

# Initialize OpenAI client
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key,
    default_headers={
        "HTTP-Referer": "http://localhost",
        "X-Title": "CandidateRecommender",
    }
)

def load_candidates(json_file):
    """Load candidates from a JSON file."""
    with open(json_file, "r") as f:
        return json.load(f)

def extract_skills_and_location(job_description):
    """Extract required skills and location from the job description using AI."""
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

    content = response.choices[0].message.content.strip()
    return json.loads(content)

def calculate_score(candidate, required_skills, job_location):
    """Calculate a score for a candidate based on skills and location."""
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

    # Adjust skill matching logic
    skill_matches = sum(1 for skill in required_skills if skill.lower() in candidate_skills)
    if skill_matches == 0:
        return 0

    skill_score = skill_matches
    experience = candidate.get("relevant_experience", candidate.get("total_experience", 0))
    exp_score = min(experience, 20)
    loc_bonus = 2 if current_loc_match else 0

    total_score = skill_score + exp_score + loc_bonus
    return total_score

def get_matching_candidates(candidates, required_skills, job_location):
    """Get candidates that match the job description."""
    matching_candidates = []
    for cand in candidates:
        score = calculate_score(cand, required_skills, job_location)
        if score > 0:
            cand['score'] = score  # Add score to candidate
            matching_candidates.append(cand)
    
    return matching_candidates

def get_top_candidates(candidates, top_n=10):  # Set default to 10
    """Get the top N candidates based on their scores."""
    candidates.sort(reverse=True, key=lambda x: x['score'])
    return candidates[:top_n]

def ai_rerank(candidates, job_description, top_n=5):
    """Re-rank candidates using AI based on the job description."""
    try:
        prompt = f"""
You are a technical recruiter. Re-rank the following candidates for the job:
"{job_description}"

Candidates:
{json.dumps(candidates, indent=2)}

Return a valid JSON array of the top {top_n} candidates, or as many as you can find,
preserving all original fields including 'score', 'name', 'email', 'phone',
'skills', 'total_experience', 'current_location', 'preferred_location', 'professional_summary'.
Do not include candidates from other locations — only consider candidates from the given city.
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

        content = response.choices[0].message.content.strip()
        parsed = json.loads(content)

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
                clean.append(normalized)
            elif isinstance(c, str):
                clean.append({"name": c, "score": "N/A"})

        # If not enough candidates are returned, fallback to local scoring
        if len(clean) < top_n:
            return candidates[:top_n]  # Return top candidates based on local scoring

        return clean[:top_n]  # Return only the top candidates as specified

    except Exception as e:
        return candidates[:top_n]  # Fallback to local scoring

def main():
    if len(sys.argv) < 4:
        print("Usage: python recommender_main.py '<Job Description>' <json_file> <number_of_candidates>")
        sys.exit(1)

    job_description = sys.argv[1]
    json_file = sys.argv[2]
    number_of_candidates = int(sys.argv[3])  # Get the desired number of candidates

    # Extract skills and location from job description
    extracted_info = extract_skills_and_location(job_description)
    required_skills = extracted_info.get("skills", [])
    job_location = extracted_info.get("location", "")

    candidates = load_candidates(json_file)
    
    # Get candidates that match the job description
    matching_candidates = get_matching_candidates(candidates, required_skills, job_location)

    # If no candidates match, exit early
    if not matching_candidates:
        print(f"\n📋 No candidates found matching the job description for: \"{job_description}\"")
        return

    # Get top candidates based on local scoring
    top_candidates = get_top_candidates(matching_candidates, top_n=10)

    # Call ai_rerank with the filtered candidates
    if top_candidates:
        top_candidates = ai_rerank(top_candidates, job_description, top_n=number_of_candidates)  # Use the specified number

    if not top_candidates:
        print(f"\n📋 No candidates found after AI re-ranking for: \"{job_description}\"")
        return

    print(f"\n📋 Top {len(top_candidates)} Candidates after AI re-ranking for: \"{job_description}\"\n")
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
#& "c:/Users/adam/OneDrive/Desktop/recommendation system/.venv/Scripts/Activate.ps1"        
#python recommender_main.py "Python Developer with 3+ years experience in Hyderabad" record_with_mock_experience.json 5
