from __future__ import annotations


class LLMClient:
    def __init__(self, model: str, timeout: float = 90.0):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "The OpenAI package is not installed. Run: pip install -r requirements.txt"
            ) from exc

        self.model = model
        self.client = OpenAI(timeout=timeout)

    def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_output_tokens: int = 1800,
    ) -> str:
        try:
            response = self.client.responses.create(
                model=self.model,
                instructions=system,
                input=user,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
            return response.output_text
        except TypeError:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=temperature,
                max_tokens=max_output_tokens,
            )
            return response.choices[0].message.content or ""
