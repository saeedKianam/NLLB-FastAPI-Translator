import requests
import json

url = "http://127.0.0.1:8000/translate_stream/"

payload = {
    "text": """
    ✅ Summary:
Switching src_lang on the fly can trigger internal rebuilds → repeated initial lag.

Best practice for APIs: preload all languages you’ll use, with separate tokenizer instances if needed.

That way, every request sees already-hot embeddings and mappings → no repeated lag.
""",
    "source_lang": "eng_Latn",
    "target_lang": "fra_Latn"
}

try:
    with requests.post(url, json=payload, stream=True) as response:
        response.raise_for_status()
        print("Received streaming translation:")
        for chunk in response.iter_content(chunk_size=1024, decode_unicode=True):
            if chunk:
                print(chunk, end='')

except requests.exceptions.RequestException as e:
    print(f"An error occurred: {e}")