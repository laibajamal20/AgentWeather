
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("Groq API key not found in .env")

client = Groq(api_key=api_key)

models = client.models.list()

print("Groq API connection successful!")
print("\nAvailable models:")

for model in models.data[:10]:
    print("-", model.id)
