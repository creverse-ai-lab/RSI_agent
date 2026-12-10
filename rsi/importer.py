"""Read an existing pipeline from its source code into this tool's step format.

A model role (IMPORT) does the reading, so the source may use any framework. The result is checked
locally the same way a repair is: the pipeline must validate and its code steps must load. Parts the step
format cannot express are reported, not approximated, and a person reviews the result before running it.
"""
from .pipeline import OPS, validate_pipeline
from .sandbox import verify_new_code

MAX_FILES = 12
MAX_CHARS = 150_000
OUTPUT_TOKENS = 16000


class ImportFailed(ValueError):
    """The source could not be turned into a valid pipeline."""


def check_files(files):
    """[{"name", "text"}] with bounded size. Returns the cleaned list."""
    if not isinstance(files, list) or not 1 <= len(files) <= MAX_FILES:
        raise ImportFailed(f"소스 파일을 1~{MAX_FILES}개 주세요.")
    cleaned = []
    for row in files:
        name, text = (row.get("name"), row.get("text")) if isinstance(row, dict) else (None, None)
        if not isinstance(name, str) or not name.strip() or not isinstance(text, str) or not text.strip():
            raise ImportFailed("각 파일에는 이름과 비어 있지 않은 내용이 필요합니다.")
        cleaned.append({"name": name.strip()[:200], "text": text})
    if sum(len(row["text"]) for row in cleaned) > MAX_CHARS:
        raise ImportFailed(f"소스가 너무 큽니다. 합쳐서 {MAX_CHARS:,}자 이하로 줄이세요.")
    return cleaned


def _texts(rows):
    return [str(row).strip() for row in rows if str(row).strip()] if isinstance(rows, list) else []


def _records(rows, keys):
    if not isinstance(rows, list):
        return []
    return [{key: str(row.get(key, "")).strip() for key in keys} for row in rows if isinstance(row, dict)]


async def import_pipeline(call, files):
    """Return {"pipeline", "input_fields", "notes", "unsupported", "reason"}; pipeline is None when nothing was found."""
    payload = {"files": check_files(files), "allowed_operation_ids": sorted(OPS)}
    rejection = None
    for attempt in range(2):
        reply = await call("IMPORT", {**payload, **({"rejected_proposal": rejection} if rejection else {})})
        if not isinstance(reply, dict) or not isinstance(reply.get("reason"), str) or not reply["reason"].strip():
            raise ImportFailed("모델이 변환 결과를 형식에 맞게 돌려주지 않았습니다.")
        result = {"pipeline": reply.get("pipeline"), "reason": reply["reason"].strip(),
                  "input_fields": _records(reply.get("input_fields"), ("name", "description")),
                  "notes": _texts(reply.get("notes")),
                  "unsupported": _records(reply.get("unsupported"), ("what", "where", "effect"))}
        if result["pipeline"] is None:
            return result
        try:
            validate_pipeline(result["pipeline"])
            # Imported code is the project's own, so it need not carry tests; any it has must pass.
            await verify_new_code(None, result["pipeline"], require_tests=False)
            return result
        except ValueError as error:
            if attempt:
                raise ImportFailed(f"변환한 파이프라인이 형식 검사를 통과하지 못했습니다: {error}") from None
            rejection = {"reason": str(error), "pipeline": result["pipeline"]}
