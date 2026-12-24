#!/usr/bin/env python3
"""
Concept Generation Module.

Generates LLM-based concept groupings with full reproducibility:
- Fixed seed per run (tied to benchmark seed)
- Structured JSON output schema
- Temperature = 0 for determinism
- Full provenance tracking
- Multi-LLM support: Gemini and Groq backends (prefix routing)

Usage:
    from triad.concept_generator import ConceptGenerator

    # Gemini (default, backward-compatible)
    generator = ConceptGenerator(api_keys=["key1", "key2"])
    concepts = generator.generate(dataset_name, feature_names, seed=42)

    # Groq
    generator = ConceptGenerator(api_keys=["key1"], model="groq:llama-3.3-70b-versatile")
    concepts = generator.generate(dataset_name, feature_names, seed=42)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import requests
from loguru import logger


# --- Backend constants ---
GROQ_BASE = "https://api.groq.com/openai/v1"
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"

# Groq models that support strict JSON schema enforcement
GROQ_SCHEMA_MODELS = {"openai/gpt-oss-120b", "openai/gpt-oss-20b"}


def _parse_retry_after(response: requests.Response) -> float | None:
    """Extract wait time from Retry-After header."""
    val = response.headers.get("Retry-After") or response.headers.get("retry-after")
    if val is None:
        return None
    try:
        return float(val)
    except ValueError:
        return None


_GROQ_STRICT_UNSUPPORTED = {"uniqueItems"}
_GEMINI_UNSUPPORTED = {"uniqueItems", "additionalProperties"}


def _strip_keywords(schema: dict, blocked: set[str]) -> dict:
    """Recursively drop keywords that a backend does not support."""
    out = {k: v for k, v in schema.items() if k not in blocked}
    if out.get("type") == "object" and "properties" in out:
        out["properties"] = {k: _strip_keywords(v, blocked) for k, v in out["properties"].items()}
    if out.get("type") == "array" and "items" in out:
        out["items"] = _strip_keywords(out["items"], blocked)
    return out


def _add_additional_properties_false(schema: dict) -> dict:
    """Recursively add additionalProperties: false and strip keywords that
    Groq strict mode rejects."""
    schema = {k: v for k, v in schema.items() if k not in _GROQ_STRICT_UNSUPPORTED}
    if schema.get("type") == "object":
        schema["additionalProperties"] = False
        if "properties" in schema:
            schema["properties"] = {
                k: _add_additional_properties_false(v)
                for k, v in schema["properties"].items()
            }
    if schema.get("type") == "array" and "items" in schema:
        schema["items"] = _add_additional_properties_false(schema["items"])
    return schema


def _sanitize_for_gemini(schema: dict) -> dict:
    """Return a schema with keywords Gemini's response_schema does not accept stripped."""
    return _strip_keywords(schema, _GEMINI_UNSUPPORTED)


def model_to_slug(model: str) -> str:
    """Convert a model string to a filesystem-safe slug.

    Examples:
        'gemini:gemini-2.5-flash' -> 'gemini_gemini-2.5-flash'
        'groq:llama-3.3-70b-versatile' -> 'groq_llama-3.3-70b-versatile'
        'groq:openai/gpt-oss-120b' -> 'groq_openai_gpt-oss-120b'
        'gemini-2.5-flash' -> 'gemini_gemini-2.5-flash'  (legacy, no prefix)
    """
    if ":" not in model:
        # Legacy model name without prefix: assume Gemini
        return f"gemini_{model}"
    return model.replace(":", "_").replace("/", "_")


PROMPT_TEMPLATE = """You are a domain analyst partitioning the features of a tabular dataset into semantically coherent concept groups. The partition will be used to explain anomaly-detection alerts at the subsystem level.

Rules:
1. Use the feature names exactly as provided. Do not rename, translate, expand, abbreviate, or invent features.
2. Every feature must appear in exactly one concept. Do not drop features or list any feature twice.
3. Each concept must contain at least two features. Singleton concepts are forbidden; if a feature looks isolated, attach it to the nearest related concept.
4. Group features by their physical or domain meaning, not by their statistical suffix. For example, "mean radius", "worst radius", and "radius error" all describe the same physical quantity and belong in one concept, not three.
5. Pick a number of concepts appropriate to the feature count: aim for 2-4 concepts when there are fewer than 10 features, 3-6 concepts when there are 10-50 features, and 4-8 concepts when there are more than 50 features.
6. Each concept name should be short, specific, and informative enough that a domain expert can act on it (e.g., "Thyroid_Hormone_Panel", "Network_Packet_Headers").

Worked example (Iris-style inputs):
Features: sepal_length, sepal_width, petal_length, petal_width
Output:
{{
  "concepts": [
    {{"name": "Sepal_Geometry", "features": ["sepal_length", "sepal_width"], "description": "Measurements of the sepal."}},
    {{"name": "Petal_Geometry", "features": ["petal_length", "petal_width"], "description": "Measurements of the petal."}}
  ],
  "reasoning": "The four features split cleanly into sepal and petal measurements, each with two features."
}}

Now do the same for the dataset below.

Dataset: {dataset_name}
Feature names: {feature_names}

Respond with the partition."""


MAX_ENUM_FEATURES = 50


def build_response_schema(feature_names: list[str]) -> dict:
    """Build a dataset-specific JSON Schema for the concept partition.

    For datasets with <= MAX_ENUM_FEATURES features we pin the feature strings
    to an enum derived from feature_names. For higher-dimensional datasets the
    enum is dropped so that the schema payload stays under provider request-size
    limits; the validator still catches hallucinated feature names post-hoc.

    In all cases the schema enforces (when the provider honours it):
    - features array has at least 2 entries and no duplicates
    - concepts array has at least 2 entries
    """
    feature_item_schema: dict = {"type": "string"}
    if len(feature_names) <= MAX_ENUM_FEATURES:
        feature_item_schema["enum"] = list(feature_names)
    return {
        "type": "object",
        "properties": {
            "concepts": {
                "type": "array",
                "minItems": 2,
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "features": {
                            "type": "array",
                            "items": feature_item_schema,
                            "minItems": 2,
                            "uniqueItems": True,
                        },
                        "description": {"type": "string"},
                    },
                    "required": ["name", "features", "description"],
                },
            },
            "reasoning": {"type": "string"},
        },
        "required": ["concepts", "reasoning"],
    }


# Legacy permissive schema: kept as a fallback for providers that reject enum with many values.
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "concepts": {
            "type": "array",
            "minItems": 2,
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "features": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 2,
                        "uniqueItems": True,
                    },
                    "description": {"type": "string"},
                },
                "required": ["name", "features", "description"],
            },
        },
        "reasoning": {"type": "string"},
    },
    "required": ["concepts", "reasoning"],
}


def validate_llm_concepts(concepts: list[dict], feature_names: list[str]) -> None:
    """
    Validate LLM-generated concepts immediately after generation.

    Checks:
    1. Each concept has at least 2 features
    2. All provided features are assigned to exactly one concept
    3. No unknown features are referenced

    Raises ValueError with detailed message if validation fails.
    """
    if not concepts:
        raise ValueError("LLM returned no concepts")

    feature_set = set(feature_names)
    feature_lower_map = {f.lower().replace(" ", "_"): f for f in feature_names}

    # Track assigned features
    assigned_features = set()
    duplicate_features = []

    for concept in concepts:
        name = concept.get("name", "Unnamed")
        features = concept.get("features", [])

        # Check minimum size
        if len(features) < 2:
            raise ValueError(
                f"Concept '{name}' has only {len(features)} feature(s). "
                f"Each concept must have at least 2 features."
            )

        # Validate each feature
        for fname in features:
            # Try to match feature to actual data features
            matched = None

            if fname in feature_set:
                matched = fname
            else:
                fname_lower = fname.lower().replace(" ", "_")
                if fname_lower in feature_lower_map:
                    matched = feature_lower_map[fname_lower]
                else:
                    # Try prefix matching for one-hot
                    prefix = fname + "_"
                    prefix_lower = fname_lower + "_"
                    for f in feature_names:
                        if f.startswith(prefix) or f.lower().replace(" ", "_").startswith(prefix_lower):
                            # Don't match here, just verify it exists
                            matched = fname
                            break

            if matched is None:
                raise ValueError(
                    f"Concept '{name}' references unknown feature '{fname}'. "
                    f"Available features: {feature_names}"
                )

            # Check for duplicates (using original name for simplicity)
            if fname in assigned_features:
                duplicate_features.append(fname)
            assigned_features.add(fname)

    if duplicate_features:
        raise ValueError(
            f"Features assigned to multiple concepts: {duplicate_features}. "
            f"Each feature should belong to exactly one concept."
        )

    # Check all features are covered (accounting for case differences)
    concept_features_lower = {f.lower().replace(" ", "_") for f in assigned_features}
    uncovered = []
    for f in feature_names:
        f_lower = f.lower().replace(" ", "_")
        # Check if covered directly or via prefix
        is_covered = f_lower in concept_features_lower
        if not is_covered:
            # Check if any concept feature is a prefix of this feature (one-hot case)
            for cf in assigned_features:
                if f.startswith(cf + "_") or f_lower.startswith(cf.lower().replace(" ", "_") + "_"):
                    is_covered = True
                    break
        if not is_covered:
            uncovered.append(f)

    if uncovered:
        raise ValueError(
            f"Not all features assigned to concepts. "
            f"Uncovered features ({len(uncovered)}): {uncovered}"
        )


@dataclass
class ConceptResult:
    """Result of concept generation."""
    dataset: str
    concepts: list[dict]
    reasoning: str
    seed: int
    model: str
    generated_at: str
    success: bool
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path):
        """Save concepts to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "ConceptResult":
        """Load concepts from JSON file."""
        with open(path) as f:
            data = json.load(f)
        if "dataset" not in data:
            data["dataset"] = ""
        # Default success=True if concepts exist and no error field
        if "success" not in data:
            data["success"] = bool(data.get("concepts")) and not data.get("error")
        if "generated_at" not in data:
            data["generated_at"] = ""
        if "model" not in data:
            data["model"] = "gemini-2.5-flash"
        if "reasoning" not in data:
            data["reasoning"] = ""
        return cls(**data)


class ConceptGenerator:
    """
    Generate semantic concepts using LLMs (Gemini or Groq).

    Model names use prefix routing:
        gemini:gemini-2.5-flash   -> Google Gemini API
        groq:llama-3.3-70b-versatile -> Groq OpenAI-compatible API
        groq:openai/gpt-oss-120b -> Groq with strict JSON schema

    Legacy model names without prefix (e.g. 'gemini-2.5-flash') are
    treated as Gemini for backward compatibility.

    Key features:
    - Deterministic: temperature=0, fixed seed, structured output
    - Reproducible: same seed always produces same concepts
    - Robust: key rotation, adaptive rate limiting, retries
    """

    def __init__(
        self,
        api_keys: list[str],
        model: str = None,
        request_delay: float = 5.0,
        max_retries: int = 10,
        timeout: int = 180,
    ):
        self.api_keys = api_keys
        self.model = model or "gemini:gemini-2.5-flash"
        self.request_delay = request_delay
        self._current_delay = request_delay
        self.max_retries = max_retries
        self.timeout = timeout
        self._key_index = 0
        self._consecutive_429s = 0

        # Parse backend from model prefix
        if self.model.startswith("groq:"):
            self.backend = "groq"
            self.model_name = self.model.removeprefix("groq:")
        elif self.model.startswith("gemini:"):
            self.backend = "gemini"
            self.model_name = self.model.removeprefix("gemini:")
        else:
            # Legacy: bare model name treated as Gemini
            self.backend = "gemini"
            self.model_name = self.model
            self.model = f"gemini:{self.model}"

    def _get_next_key(self) -> str:
        """Rotate through API keys."""
        key = self.api_keys[self._key_index % len(self.api_keys)]
        self._key_index += 1
        return key

    def _adaptive_delay(self, success: bool):
        """Adjust delay based on recent rate limit history."""
        if success:
            self._consecutive_429s = 0
            self._current_delay = max(self.request_delay, self._current_delay * 0.9)
        else:
            self._consecutive_429s += 1
            self._current_delay = min(self._current_delay * 1.5, 60.0)

    def _call_api(self, prompt: str, seed: int, schema: dict) -> Dict:
        """Call LLM API with structured output, routing to the correct backend."""
        if self._current_delay > 0:
            time.sleep(self._current_delay)

        if self.backend == "groq":
            return self._call_groq(prompt, seed, schema)
        return self._call_gemini(prompt, seed, schema)

    def _call_gemini(self, prompt: str, seed: int, schema: dict) -> Dict:
        """Call Gemini API with structured output."""
        url = f"{GEMINI_BASE}/models/{self.model_name}:generateContent"

        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "seed": seed,
                "topK": 1,
                "topP": 1.0,
                "response_mime_type": "application/json",
                "response_schema": _sanitize_for_gemini(schema),
            },
        }

        last_error = None
        for attempt in range(self.max_retries):
            api_key = self._get_next_key()

            try:
                response = requests.post(
                    url,
                    params={"key": api_key},
                    json=payload,
                    timeout=self.timeout,
                )

                if response.status_code == 200:
                    self._adaptive_delay(success=True)
                    data = response.json()
                    text = data["candidates"][0]["content"]["parts"][0]["text"]
                    return json.loads(text)

                if response.status_code == 429:
                    self._adaptive_delay(success=False)
                    retry_after = _parse_retry_after(response)
                    if retry_after:
                        wait = retry_after + 1.0
                    else:
                        wait = min(30 * (2 ** attempt), 300)
                    logger.warning(
                        f"Gemini rate limited (attempt {attempt+1}/{self.max_retries}), "
                        f"waiting {wait:.0f}s"
                    )
                    time.sleep(wait)
                    last_error = "Rate limited (429)"

                elif response.status_code >= 500:
                    wait = min(15 * (2 ** attempt), 180)
                    logger.warning(f"Gemini server error {response.status_code}, retrying in {wait}s...")
                    time.sleep(wait)
                    last_error = f"Server error: {response.status_code}"

                else:
                    last_error = f"Gemini API error: {response.status_code} {response.text[:200]}"
                    time.sleep(10)

            except requests.exceptions.Timeout:
                wait = min(15 * (2 ** attempt), 180)
                last_error = f"Timeout after {self.timeout}s"
                logger.warning(f"Request timeout, retrying in {wait}s...")
                time.sleep(wait)
            except Exception as e:
                last_error = str(e)
                time.sleep(10)

        raise RuntimeError(f"Gemini failed after {self.max_retries} retries: {last_error}")

    def _call_groq(self, prompt: str, seed: int, schema: dict) -> Dict:
        """Call Groq API with structured output."""
        url = f"{GROQ_BASE}/chat/completions"

        if self.model_name in GROQ_SCHEMA_MODELS:
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": "concept_response",
                    "strict": True,
                    "schema": _add_additional_properties_false(schema),
                },
            }
            max_tokens = 4096
            json_instruction = ""
        else:
            response_format = {"type": "json_object"}
            max_tokens = 4096
            schema_str = json.dumps(schema, indent=2)
            json_instruction = (
                f"\n\nRespond with ONLY a JSON object matching this schema, no other text:\n{schema_str}"
            )

        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt + json_instruction}],
            "temperature": 0,
            "seed": seed,
            "max_tokens": max_tokens,
            "response_format": response_format,
        }

        last_error = None
        n_keys = len(self.api_keys)

        for attempt in range(self.max_retries):
            keys_tried = 0
            while keys_tried < n_keys:
                api_key = self._get_next_key()
                headers = {
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                }

                try:
                    response = requests.post(
                        url, headers=headers, json=payload, timeout=self.timeout
                    )

                    if response.status_code == 200:
                        self._adaptive_delay(success=True)
                        data = response.json()
                        text = data["choices"][0]["message"]["content"]
                        start = text.find("{")
                        end = text.rfind("}") + 1
                        if start >= 0 and end > start:
                            return json.loads(text[start:end])
                        raise ValueError(f"No valid JSON in response: {text[:200]}")

                    if response.status_code == 429:
                        keys_tried += 1
                        key_idx = (self._key_index - 1) % n_keys
                        if keys_tried < n_keys:
                            logger.debug(
                                f"Key {key_idx} rate limited, trying next key ({keys_tried}/{n_keys})"
                            )
                            time.sleep(1)
                            continue
                        # All keys exhausted for this attempt
                        self._adaptive_delay(success=False)
                        retry_after = _parse_retry_after(response)
                        if retry_after:
                            wait = min(retry_after + 1.0, 120)
                        else:
                            wait = min(15 * (2 ** attempt), 120)
                        logger.warning(
                            f"All {n_keys} keys rate limited (attempt {attempt+1}/{self.max_retries}), "
                            f"waiting {wait:.0f}s"
                        )
                        time.sleep(wait)
                        last_error = "Rate limited (429)"
                        break

                    elif response.status_code >= 500:
                        wait = min(10 * (2 ** attempt), 120)
                        logger.warning(
                            f"Groq server error {response.status_code}, retrying in {wait}s..."
                        )
                        time.sleep(wait)
                        last_error = f"Server error: {response.status_code}"
                        break

                    else:
                        last_error = f"Groq API error: {response.status_code} {response.text[:200]}"
                        time.sleep(5)
                        break

                except requests.exceptions.Timeout:
                    wait = min(10 * (2 ** attempt), 120)
                    last_error = f"Timeout after {self.timeout}s"
                    logger.warning(f"Request timeout, retrying in {wait}s...")
                    time.sleep(wait)
                    break
                except Exception as e:
                    last_error = str(e)
                    time.sleep(5)
                    break

        raise RuntimeError(f"Groq failed after {self.max_retries} retries: {last_error}")

    def generate(
        self,
        dataset_name: str,
        feature_names: list[str],
        seed: int,
        validation_retries: int = 5,
    ) -> ConceptResult:
        """
        Generate concepts for a dataset with a specific seed.

        Args:
            dataset_name: Name of the dataset
            feature_names: List of feature names
            seed: Random seed (should match benchmark seed)
            validation_retries: How many times to retry if LLM output fails validation

        Returns:
            ConceptResult with concepts and provenance
        """
        prompt = PROMPT_TEMPLATE.format(
            dataset_name=dataset_name,
            feature_names=", ".join(feature_names)
        )
        schema = build_response_schema(feature_names)

        generated_at = datetime.now(timezone.utc).isoformat()

        last_error = None
        for attempt in range(validation_retries):
            # Vary seed significantly on retries to get different outputs
            retry_seed = seed + attempt * 1000
            result = self._call_api(prompt, retry_seed, schema)
            concepts = result.get("concepts", [])

            try:
                validate_llm_concepts(concepts, feature_names)
                logger.info(f"Validated {len(concepts)} concepts covering all {len(feature_names)} features")

                return ConceptResult(
                    dataset=dataset_name,
                    concepts=concepts,
                    reasoning=result.get("reasoning", ""),
                    seed=seed,
                    model=self.model,
                    generated_at=generated_at,
                    success=True,
                )
            except ValueError as e:
                last_error = str(e)
                logger.warning(
                    f"Validation failed (attempt {attempt+1}/{validation_retries}): {e}"
                )

        raise RuntimeError(
            f"Concept generation failed after {validation_retries} validation retries: {last_error}"
        )
