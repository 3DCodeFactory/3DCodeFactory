import base64
import json
import mimetypes
import time
from pathlib import Path
import httpx
from .storage import save, sha, hash_value


def image_part(path):
    p = Path(path)
    mime = mimetypes.guess_type(p.name)[0] or "image/png"
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()}}


def parse_json(text):
    value = text.strip()
    if value.startswith("```"):
        value = value.split("\n", 1)[1].rsplit("```", 1)[0]
    obj = json.loads(value)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    return obj


class Provider:
    def __init__(self, config, trial_id="standalone"):
        self.config = config
        self.routing_key = hash_value([config.execution.routing_namespace, trial_id])

    def post(self, role, endpoint, payload):
        model = self.config.models[role]
        if not model.base_url:
            raise ValueError(f"Configure models.{role}.base_url")
        key = model.key()
        
        try:
            headers = {"Authorization": "Bearer " + key, **{h: self.routing_key for h in model.routing_headers}}
            with httpx.Client(timeout=model.timeout_seconds, follow_redirects=False) as client:
                for attempt in range(self.config.execution.request_retries + 1):
                    response = client.post(model.base_url.rstrip("/") + endpoint, headers=headers, json=payload)
                    if response.status_code == 429 and attempt < self.config.execution.request_retries:
                        time.sleep(min(60, self.config.execution.retry_backoff_seconds * 2 ** attempt))
                        continue
                    if response.status_code >= 300:
                        raise RuntimeError(f"{role} HTTP {response.status_code}; operation held for reconciliation")
                    value = response.json()
                    value["_transport"] = {"retries_after_429": attempt, "routing_key": self.routing_key}
                    return value
        except (httpx.HTTPError, ValueError) as e:
            raise RuntimeError(f"{role} transport/JSON failure; operation held for reconciliation") from None

    def chat(self, role, prompt, payload, images, directory):
        m = self.config.models[role]
        content = [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]
        content.extend(image_part(p) for p in images)
        body = dict(model=m.model, temperature=m.temperature, top_p=m.top_p, max_tokens=m.max_tokens,
                    messages=[{"role": "system", "content": prompt}, {"role": "user", "content": content}], **m.extra_body)
        response = self.post(role, "/chat/completions", body)
        choice = response["choices"][0]
        save(directory / "response.json", response)
        if choice.get("finish_reason") != "stop":
            raise ValueError("Incomplete model response; cannot validate or continue")
        return parse_json(choice["message"]["content"])

    def generate_image(self, spec, directory):
        m = self.config.models["image"]
        call = spec["image_generation_call"]
        body = dict(model=m.model, prompt=call["image_prompt"], size=self.config.synthesis.image_size,
                    quality=self.config.synthesis.image_quality, **m.extra_body)
        save(directory / "image-request.json", body)
        response = self.post("image", "/images/generations", body)
        datum = response["data"][0]
        path = directory / "reference.png"
        if "b64_json" not in datum:
            raise ValueError("Image endpoint must return b64_json; URL-only responses require an adapter")
        path.write_bytes(base64.b64decode(datum["b64_json"], validate=True))
        from PIL import Image
        with Image.open(path) as img:
            img.verify()
        metadata = {k: v for k, v in response.items() if k != "data"}
        metadata["data"] = [{k: v for k, v in datum.items() if k != "b64_json"}]
        save(directory / "image-response.json", metadata)
        if metadata.get("model") and metadata["model"] != m.model:
            raise ValueError("Image endpoint returned a different model")
        if metadata.get("quality") and metadata["quality"] != self.config.synthesis.image_quality:
            raise ValueError("Image endpoint returned a different quality setting")
        return {"path": str(path), "sha256": sha(path), "metadata": metadata}
