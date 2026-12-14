import json
import os
import time
from typing import Any, Dict, Optional

_DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "config.json")
_MODEL_KEY = "gemini3pro"

def _load_config() -> Dict[str, Any]:
    config_path = os.environ.get("API_CONFIG_PATH") or _DEFAULT_CONFIG_PATH
    if not os.path.isabs(config_path):
        config_path = os.path.join(os.path.dirname(__file__), "..", config_path)
    
    with open(config_path, "r") as f:
        meta_config = json.load(f)
    
    model_config = meta_config.get(_MODEL_KEY, {})
    
    return {
        "MODEL": model_config.get("model", _MODEL_KEY),
        "API_KEY": model_config.get("api_key"),
        "API_BASE": model_config.get("base_url"),
        "TEMPERATURE": model_config.get("temperature", 0.0),
    }

configs = _load_config()

def get_chat_completion(messages, temperature: Optional[float] = None, tools=None, parallel_tool_calls: bool = False):
    from openai import OpenAI

    if temperature is None or temperature != 1:
        temperature = 1


    client_args = {"api_key": configs["API_KEY"], "timeout": 1800.0}
    if configs["API_BASE"]:
        client_args["base_url"] = configs["API_BASE"]
    client = OpenAI(**client_args)

    request_args: Dict[str, Any] = {
        "model": configs["MODEL"],
        "input": messages,
        "temperature": temperature,
        "reasoning": {"effort": "medium"},
        "stream": True,
    }
    if tools:
        request_args["tools"] = tools

    for _ in range(3):
        try:
            print("Streaming from Savant...", end="", flush=True)
            full_text = []
            stream = client.responses.create(**request_args)
            for event in stream:
                if getattr(event, "type", "") == "response.output_text.delta":
                    full_text.append(event.delta)
                    print(".", end="", flush=True)
            print(" Done!")
            return "".join(full_text)
        except Exception as e:
            print(f"\nError: {e}")
            if "429" in str(e):
                print("Rate limit exceeded. Waiting for 2 seconds.")
                time.sleep(2)
                continue
            raise e



if __name__ == "__main__":
    print(f"Model: {configs['MODEL']}")
    response = get_chat_completion([{"role": "user", "content": "123+321=?"}])
    print(response)