import os
from dotenv import load_dotenv
from openai import OpenAI

MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
load_dotenv(".env")
client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=os.environ["NVIDIA_API_KEY"])
resp = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "Reply with exactly: CONNECTION OK"}],
    max_tokens=2000,
    temperature=0,
)
print("Model:", resp.model)
print("Reply:", resp.choices[0].message.content)
print("Tokens used:", resp.usage)
