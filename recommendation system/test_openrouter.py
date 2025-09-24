from openai import OpenAI

# Point to OpenRouter instead of api.openai.com
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key="sk-or-v1-",
    default_headers={
        "HTTP-Referer": "http://localhost",  # Change to your actual domain if deployed
        "X-Title": "TestApp",
    }
)

response = client.chat.completions.create(
    model="openai/gpt-3.5-turbo",
    messages=[
        {"role": "user", "content": "Say hello"}
    ]
)

print(response.choices[0].message.content)

import os
from dotenv import load_dotenv

load_dotenv()
print(os.getenv("OPENROUTER_API_KEY"))
