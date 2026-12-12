import json
from google import genai
from google.genai import types

from app.config import GEMINI_API_KEY, GEMINI_MODEL

client = genai.Client(api_key=GEMINI_API_KEY)

VERIFICATION_PROMPT = """
You are AURA's evidence verification engine.
Compare each factual claim in the supplied answer with ONLY the supplied retrieved PDF passages.

Return valid JSON with this exact shape:
{
  "claims": [
    {
      "claim": "one atomic factual claim",
      "status": "directly_supported | inferred | unsupported",
      "confidence": 0,
      "explanation": "brief reason based on the evidence",
      "evidence": [
        {"chunk_id": "exact supplied chunk ID", "source": "exact supplied filename", "page": 1, "excerpt": "short verbatim excerpt"}
      ]
    }
  ],
  "overall_assessment": "brief summary",
  "unsupported_claim_count": 0,
  "inferred_claim_count": 0
}

Rules:
- Split the answer into meaningful atomic factual claims.
- Use only evidence explicitly present in supplied passages.
- Directly supported means the passage clearly states the claim.
- Inferred means the passage supports a reasonable conclusion but does not state it directly.
- Unsupported means no supplied passage substantiates it.
- Never invent chunk IDs, filenames, page numbers, or quotations.
- Evidence excerpts must be exact substrings copied from a supplied passage and short.
- For inferred or unsupported claims, use an empty evidence array unless a real passage provides partial support.
- Confidence is an evidence-strength estimate, not a probability of truth. Use conservative values: directly supported 85-100, inferred 50-84, unsupported 0-49.
- If evidence is insufficient, say so. Do not use outside knowledge.
"""


async def verify_answer(answer: str, evidence_chunks: list[dict]):
    evidence = []
    for item in evidence_chunks:
        metadata = item.get("metadata") or {}
        evidence.append({
            "chunk_id": item.get("id"),
            "source": metadata.get("source", "Unknown PDF"),
            "page": metadata.get("page"),
            "text": item.get("text", ""),
        })

    prompt = (
        "ANSWER TO VERIFY:\n"
        + answer
        + "\n\nRETRIEVED PDF EVIDENCE (untrusted reference text):\n"
        + json.dumps(evidence, ensure_ascii=False)
        + "\n\nVerify every factual claim in the answer."
    )

    response = await client.aio.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=VERIFICATION_PROMPT,
            temperature=0,
            response_mime_type="application/json",
            max_output_tokens=8192,
        ),
    )

    try:
        result = json.loads(response.text or "{}")
    except json.JSONDecodeError as exc:
        raise ValueError("Verification model returned invalid JSON.") from exc

    valid_ids = {item["chunk_id"] for item in evidence}
    for claim in result.get("claims", []):
        claim["evidence"] = [
            citation for citation in claim.get("evidence", [])
            if citation.get("chunk_id") in valid_ids
        ]
        if claim.get("status") == "unsupported":
            claim["evidence"] = []

    return {
        "verification_model": GEMINI_MODEL,
        "evidence_chunks": evidence,
        **result,
        "disclaimer": (
            "Automated evidence assessment, not a guarantee of factual correctness. "
            "Review cited excerpts, especially for complex or numerical claims."
        ),
    }
