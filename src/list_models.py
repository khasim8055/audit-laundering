import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(".env")
client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=os.environ["NVIDIA_API_KEY"])
ids = sorted(m.id for m in client.models.list())
print(len(ids), "models available")
for i in ids:
    if any(k in i.lower() for k in ("gpt-oss", "nemotron", "llama-3.3", "qwen3")):
        print(" ", i)
