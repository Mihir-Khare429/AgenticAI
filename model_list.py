import os
import google.generativeai as genai

os.environ["GOOGLE_API_KEY"] = "your api key here"  # Replace with your actual API key
genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

print("Available Models:")
for m in genai.list_models():
    if 'generateContent' in m.supported_generation_methods:
        print(m.name)