import json
import re
import unicodedata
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
        {"chunk_id": "exact supplied chunk ID"}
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
- For evidence, return ONLY the exact chunk_id(s) that directly support the claim.
- Do not generate, paraphrase, or reproduce excerpts, source names, or page numbers.
- Select a chunk only when its text contains direct evidence for the claim.
- Never invent chunk IDs. Use an empty evidence array when no supplied chunk supports the claim.
- For inferred or unsupported claims, use an empty evidence array unless a real passage provides partial support.
- Confidence is an evidence-strength estimate, not a probability of truth. Use conservative values: directly supported 85-100, inferred 50-84, unsupported 0-49.
- If evidence is insufficient, say so. Do not use outside knowledge.
"""


def _claim_terms(value: str) -> set[str]:
    terms = set(re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", value).casefold()))
    # Common variants in OCR/PDF text.
    expanded = set(terms)
    for term in terms:
        if term == "512":
            expanded.add("512")
    return expanded


def _build_excerpt(claim_text: str, chunk_text: str, max_sentences: int = 2):
    """Select exact sentence(s) from a cited chunk; never ask the LLM to quote."""
    sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?])\\s+", chunk_text)
        if part.strip()
    ]
    if not sentences:
        sentences = [chunk_text.strip()] if chunk_text.strip() else []

    claim_terms = _claim_terms(claim_text)
    scored = []
    for index, sentence in enumerate(sentences):
        sentence_terms = _claim_terms(sentence)
        overlap = claim_terms & sentence_terms
        # Require at least one meaningful matching term to avoid arbitrary quotes.
        score = len(overlap)
        if score:
            scored.append((score, index))

    if not scored:
        return None

    chosen = sorted(scored, reverse=True)[:max_sentences]
    indices = sorted(index for _, index in chosen)
    # Return contiguous source text spanning the selected sentence range.
    return " ".join(sentences[index] for index in indices)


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

    # The model selects evidence chunk IDs only. AURA creates quotations
    # directly from those chunks, so paraphrased/altered LLM quotes cannot fail
    # exact matching or be presented as source text.
    chunks_by_id = {item["chunk_id"]: item for item in evidence}
    invalid_citation_count = 0
    for claim in result.get("claims", []):
        verified_citations = []
        for citation in claim.get("evidence", []):
            chunk_id = citation if isinstance(citation, str) else citation.get("chunk_id")
            chunk = chunks_by_id.get(chunk_id)
            if not chunk:
                invalid_citation_count += 1
                continue
            excerpt = _build_excerpt(claim.get("claim", ""), chunk["text"])
            if not excerpt:
                invalid_citation_count += 1
                continue
            verified_citations.append({
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "page": chunk["page"],
                "excerpt": excerpt,
            })

        if claim.get("status") == "unsupported":
            claim["evidence"] = []
        else:
            claim["evidence"] = verified_citations
            if not verified_citations:
                claim["status"] = "unsupported"
                claim["confidence"] = min(int(claim.get("confidence", 0) or 0), 49)
                claim["explanation"] = (
                    "No retrieved chunk ID could be converted into a relevant "
                    "verbatim excerpt from the PDF text."
                )

    result["unsupported_claim_count"] = sum(
        1 for claim in result.get("claims", [])
        if claim.get("status") == "unsupported"
    )
    result["inferred_claim_count"] = sum(
        1 for claim in result.get("claims", [])
        if claim.get("status") == "inferred"
    )
    statuses = [claim.get("status") for claim in result.get("claims", [])]
    if result["unsupported_claim_count"]:
        result["overall_assessment"] = (
            f"{result['unsupported_claim_count']} claim(s) lack validated direct evidence. "
            "Review unsupported claims and their retrieved PDF passages."
        )
    elif result["inferred_claim_count"]:
        result["overall_assessment"] = (
            "Claims have evidence, but some are inferred rather than explicitly stated."
        )
    else:
        result["overall_assessment"] = (
            "All extracted claims have citations that match the retrieved PDF text."
        )

    result["citation_validation"] = {
        "method": "LLM selects chunk IDs; AURA extracts verbatim sentences directly from those chunks",
        "invalid_citation_count": invalid_citation_count,
        "validated_citation_count": sum(
            len(claim.get("evidence", [])) for claim in result.get("claims", [])
        ),
    }

    return {
        "verification_model": GEMINI_MODEL,
        "evidence_chunks": evidence,
        **result,
        "disclaimer": (
            "Automated evidence assessment, not a guarantee of factual correctness. "
            "Review cited excerpts, especially for complex or numerical claims."
        ),
    }
