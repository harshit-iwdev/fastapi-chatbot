import json
from typing import List, Dict

def build_fine_tune_jsonl(chat_examples: List[Dict], output_path: str):
    """
    Converts chat examples into OpenAI fine-tune JSONL format.
    Example input:
    [
      {"user": "I'm anxious about eating.", "assistant": "That sounds tough. Try a grounding tool."},
      {"user": "I skipped lunch.", "assistant": "I notice you're feeling restricted. Let's reflect gently."}
    ]
    """
    with open(output_path, "w") as f:
        for example in chat_examples:
            formatted = {
                "messages": [
                    {"role": "user", "content": example["user"]},
                    {"role": "assistant", "content": example["assistant"]}
                ]
            }
            f.write(json.dumps(formatted) + "\n")
    return output_path
