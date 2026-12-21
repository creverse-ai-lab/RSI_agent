"""One file format for evaluation cases, as CSV or Excel, read and written with the standard library.

Columns (first row):  구역 | 사례ID | 입력 | 기대값 | 검수의견 | 반려출력 | 반려사유
  구역      설계, 개발, 최종 or 설계검증 (design, dev, final, design_validation are accepted too).
            설계검증 rows become `design_validation`, present only when the file has such rows
  사례ID    optional; a blank cell gets "<split>-<n>"
  입력      required. JSON is recognised ({"text": "..."}, [1, 2], 3, true); anything else is the text as written.
            TRUE and FALSE, as Excel writes boolean cells to CSV, are booleans too; "TRUE" in double quotes is text.
            An Excel cell formatted as a date or time is read as ISO text (YYYY-MM-DD, HH:MM:SS or both joined by T),
            not as Excel's serial number
  기대값    optional, same rule as 입력. A blank cell means the case has no expected value
  검수의견  optional reviewer note or failure reason
  반려출력  optional, 설계 and 설계검증 rows only: an output a person rejected for this input, same rule as 입력
  반려사유  optional reason for that rejection
"""
import csv
import io
import json
import math
import re
import zipfile
from datetime import date, datetime, timedelta
from xml.etree import ElementTree
from xml.sax.saxutils import escape

SPLITS = ("design", "dev", "final")
# Excel's built-in number formats that show a date or a time.
DATE_FORMATS = {*range(14, 23), *range(27, 37), *range(45, 48), *range(50, 59)}
HEADERS = ("구역", "사례ID", "입력", "기대값", "검수의견", "반려출력", "반려사유")
MAX_ROWS = 2000
MAX_SHEET_BYTES = 20_000_000
_COLUMNS = {"구역": "split", "구분": "split", "split": "split",
            "사례id": "id", "id": "id",
            "입력": "input", "input": "input",
            "기대값": "expected", "정답": "expected", "expected": "expected",
            "검수의견": "review", "실패사유": "review", "review": "review",
            "반려출력": "rejected", "나쁜예시": "rejected", "rejected": "rejected",
            "반려사유": "rejected_review", "rejectedreview": "rejected_review",
            "sourceid": "source_id", "scope": "scope"}
_SPLIT_NAMES = {"설계": "design", "골든": "design", "design": "design",
                "개발": "dev", "실패": "dev", "dev": "dev",
                "최종": "final", "최종확인": "final", "final": "final",
                "설계검증": "design_validation", "design_validation": "design_validation"}
EXAMPLE_ROWS = (
    ("설계", "golden-1", '{"text": "  Home  "}', "Home", "내부 문자는 그대로 두고 양끝 공백만 지운다", "home", "대소문자를 바꿨음"),
    ("개발", "fail-1", '{"text": "  Blue Door"}', "Blue Door", "앞쪽 공백이 그대로 남아 있음"),
    ("개발", "ok-1", '{"text": "A  B"}', "A  B", ""),
    ("최종", "check-1", '{"text": "Red  Room "}', "Red  Room", ""),
)
GUIDE_ROWS = (
    ("열", "쓰는 법"),
    ("구역", ("설계, 설계검증, 개발, 최종 중 하나를 쓴다. 설계는 기준 작성용, 개발은 수정용, 최종은 마지막 확인용이다. "
             "선택 사항인 설계검증은 의미 채점 기준을 별도로 확인하는 데 쓴다.")),
    ("사례ID", "사례를 구분하는 이름. 비우면 자동으로 붙는다. 파일 안에서 겹치면 안 된다"),
    ("입력", "파이프라인에 넣을 값. 필수. {\"text\": \"...\"}처럼 쓰면 객체로, 그 밖에는 적은 글자 그대로 문자열로 읽는다"),
    ("기대값", "설계와 설계검증에는 정답을 적는다. 개발과 최종은 가이드가 있는 의미 채점에서만 비울 수 있다."),
    ("검수의견", "사람이 본 문제나 실패 사유. 선택"),
    ("반려출력", "설계와 설계검증에만 쓴다. 기대값과 달라야 한다. 설계검증에는 서로 다른 원본 2건 이상의 반려출력이 필요하다."),
    ("반려사유", "반려출력을 반려한 이유. 선택"),
    ("", ""),
    ("주의", "첫 시트의 예시 행은 지우고 쓴다. 같은 입력을 두 구역에 함께 넣을 수 없다. "
           "숫자나 true처럼 보이는 문자열은 \"123\"처럼 큰따옴표로 감싼다. TRUE와 FALSE도 참·거짓 값으로 읽으므로 "
           "글자로 쓰려면 \"TRUE\"처럼 감싼다. 엑셀의 날짜 칸은 일련번호가 아니라 2024-01-31 같은 YYYY-MM-DD 글자로 읽는다"),
)


class CaseFileError(ValueError):
    """The file does not follow the case format; the message names the row."""


def template_csv():
    """UTF-8 with a byte-order mark, so Excel opens the Korean headers correctly."""
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\r\n")
    writer.writerow(HEADERS)
    writer.writerows(EXAMPLE_ROWS)
    return text.getvalue().encode("utf-8-sig")


def _letters(index):
    name = ""
    while True:
        index, rest = divmod(index, 26)
        name = chr(65 + rest) + name
        if not index:
            return name
        index -= 1


def _sheet(rows, widths):
    cols = "".join(f'<col min="{i + 1}" max="{i + 1}" width="{w}" customWidth="1"/>' for i, w in enumerate(widths))
    body = []
    for number, row in enumerate(rows, 1):
        cells = "".join(f'<c r="{_letters(i)}{number}" t="inlineStr"><is><t xml:space="preserve">{escape(str(value))}</t></is></c>'
                        for i, value in enumerate(row) if value != "")
        body.append(f'<row r="{number}">{cells}</row>')
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f'<cols>{cols}</cols><sheetData>{"".join(body)}</sheetData></worksheet>')


def template_xlsx():
    """A minimal workbook: the case sheet first, then a sheet that explains each column."""
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    package = "http://schemas.openxmlformats.org/package/2006"
    head = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    files = {
        "[Content_Types].xml": head + f'<Types xmlns="{package}/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/worksheets/sheet2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '</Types>',
        "_rels/.rels": head + f'<Relationships xmlns="{package}/relationships">'
        f'<Relationship Id="rId1" Type="{rel}/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        "xl/workbook.xml": head + f'<workbook xmlns="{main}" xmlns:r="{rel}"><sheets>'
        '<sheet name="사례" sheetId="1" r:id="rId1"/><sheet name="작성 안내" sheetId="2" r:id="rId2"/></sheets></workbook>',
        "xl/_rels/workbook.xml.rels": head + f'<Relationships xmlns="{package}/relationships">'
        f'<Relationship Id="rId1" Type="{rel}/worksheet" Target="worksheets/sheet1.xml"/>'
        f'<Relationship Id="rId2" Type="{rel}/worksheet" Target="worksheets/sheet2.xml"/></Relationships>',
        "xl/worksheets/sheet1.xml": _sheet((HEADERS, *EXAMPLE_ROWS), (10, 16, 44, 32, 44, 32, 32)),
        "xl/worksheets/sheet2.xml": _sheet(GUIDE_ROWS, (12, 110)),
    }
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return data.getvalue()


def _xml(archive, name):
    info = archive.getinfo(name)
    if info.file_size > MAX_SHEET_BYTES:
        raise CaseFileError("엑셀 파일이 너무 큽니다.")
    raw = archive.read(name)
    if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
        raise CaseFileError("엑셀 파일 형식이 올바르지 않습니다.")
    return ElementTree.fromstring(raw)


def _text(node, ns):
    """Text of a string item, without the phonetic guide runs Excel adds for CJK text."""
    return "".join(t.text or "" for t in node.iter(f"{ns}t")
                   if not any(t in list(ph.iter()) for ph in node.iter(f"{ns}rPh")))


def _date_styles(archive, names):
    """Indexes of the cell styles whose number format shows a date or time. Unusable styles give none, so the cells
    read as numbers as they did before styles were read."""
    if "xl/styles.xml" not in names:
        return set()
    try:
        styles = _xml(archive, "xl/styles.xml")
        ns = styles.tag[:styles.tag.index("}") + 1] if styles.tag.startswith("{") else ""
        custom = {}
        for fmt in styles.iter(f"{ns}numFmt"):
            # Quoted text, [colour] or [condition] sections, escaped and padding characters show no date part.
            code = re.sub(r'"[^"]*"|\[[^\]]*\]|\\.|[_*].', "", fmt.get("formatCode") or "")
            custom[int(fmt.get("numFmtId"))] = code.lower() != "general" and re.search(r"[ymdhs]", code, re.I) is not None
        xfs = styles.find(f"{ns}cellXfs")
        return {index for index, xf in enumerate(xfs if xfs is not None else ())
                if custom.get(int(xf.get("numFmtId") or 0), int(xf.get("numFmtId") or 0) in DATE_FORMATS)}
    except (CaseFileError, ValueError, TypeError, ElementTree.ParseError):
        return set()


def _excel_date(text, date1904):
    """ISO text of an Excel date serial: a whole day is a date, a value below 1 a time, anything else both."""
    try:
        serial = float(text)
        if not math.isfinite(serial) or serial < 0:
            raise ValueError
        # A time just before midnight stays a time instead of rounding up to the next day.
        days, seconds = divmod(min(round(serial * 86400), 86399) if serial < 1 else round(serial * 86400), 86400)
        clock = f"{seconds // 3600:02}:{seconds // 60 % 60:02}:{seconds % 60:02}"
        if serial < 1:
            return clock
        if date1904:
            day = (date(1904, 1, 1) + timedelta(days=days)).isoformat()
        else:
            # Serial 1 is 1900-01-01, and Excel counts a 1900-02-29 that never was as serial 60.
            day = ("1900-02-29" if days == 60
                   else (date(1899, 12, 31 if days < 60 else 30) + timedelta(days=days)).isoformat())
        return day if not seconds else f"{day}T{clock}"
    except (ValueError, OverflowError):
        raise CaseFileError(f"날짜 칸의 값 {text!r}는 날짜로 바꿀 수 없습니다. 엑셀에서 날짜를 고치거나 칸 서식을 일반으로 바꾸세요.") from None


def read_xlsx(data):
    """Rows of the first sheet as lists of strings."""
    return _sheet_rows(data)[0]


def _sheet_rows(data):
    """The first sheet's nonblank rows and their row numbers in the sheet, which may skip blank rows."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise CaseFileError("엑셀(.xlsx) 파일을 읽을 수 없습니다. 예전 형식(.xls)이면 .xlsx로 다시 저장하세요.") from None
    with archive:
        names = set(archive.namelist())
        try:
            workbook = _xml(archive, "xl/workbook.xml")
            ns = workbook.tag[:workbook.tag.index("}") + 1]
            rel_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
            first = workbook.find(f"{ns}sheets")[0].get(f"{rel_ns}id")
            target = next(r.get("Target") for r in _xml(archive, "xl/_rels/workbook.xml.rels") if r.get("Id") == first)
            path = target.lstrip("/") if target.startswith("/") else "xl/" + target
            sheet = _xml(archive, path)
            strings = ([_text(item, ns) for item in _xml(archive, "xl/sharedStrings.xml")]
                       if "xl/sharedStrings.xml" in names else [])
            setting = workbook.find(f"{ns}workbookPr")
            date1904 = setting is not None and setting.get("date1904") in ("1", "true")
        except CaseFileError:
            raise
        except (KeyError, IndexError, StopIteration, ValueError, ElementTree.ParseError):
            raise CaseFileError("엑셀 파일에서 첫 시트를 찾을 수 없습니다.") from None
        dates = _date_styles(archive, names)
        rows, numbers, number = [], [], 0
        for row in sheet.iter(f"{ns}row"):
            number = int(row.get("r")) if (row.get("r") or "").isdecimal() else number + 1
            cells = []
            for cell in row.iter(f"{ns}c"):
                ref = re.match(r"[A-Z]+", cell.get("r") or "")
                index = len(cells)
                if ref:
                    index = 0
                    for letter in ref.group():
                        index = index * 26 + ord(letter) - 64
                    index -= 1
                kind, value = cell.get("t"), cell.find(f"{ns}v")
                if kind == "inlineStr":
                    text = _text(cell, ns)
                elif value is None or value.text is None:
                    text = ""
                elif kind == "s":
                    if not value.text.strip().isdecimal() or int(value.text) >= len(strings):
                        raise CaseFileError("엑셀 파일의 글자 목록이 손상되었습니다. 엑셀에서 다시 저장하세요.")
                    text = strings[int(value.text)]
                elif kind == "b":
                    text = "true" if value.text == "1" else "false"
                elif kind in (None, "n") and (cell.get("s") or "").isdecimal() and int(cell.get("s")) in dates:
                    try:
                        text = _excel_date(value.text, date1904)
                    except CaseFileError as error:
                        raise CaseFileError(f"{number}행: {error}") from None
                else:
                    text = value.text
                cells.extend([""] * (index - len(cells) + 1))
                cells[index] = text
            if not any(cell.strip() for cell in cells):
                continue  # a formatted but empty row
            rows.append(cells)
            numbers.append(number)
            if len(rows) > MAX_ROWS + 1:
                raise CaseFileError(f"사례는 {MAX_ROWS}행까지 읽습니다.")
        return rows, numbers


def read_csv(data):
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = data.decode("cp949")  # what Korean Excel writes for "CSV (쉼표로 분리)"
        except UnicodeDecodeError:
            raise CaseFileError("CSV 파일의 글자 인코딩을 읽을 수 없습니다. UTF-8로 저장하세요.") from None
    try:
        rows = list(csv.reader(io.StringIO(text, newline="")))
    except csv.Error as error:
        raise CaseFileError(f"CSV 형식이 올바르지 않습니다: {error}") from None
    if sum(any(cell.strip() for cell in row) for row in rows) > MAX_ROWS + 1:
        raise CaseFileError(f"사례는 {MAX_ROWS}행까지 읽습니다.")
    return rows


def _reject(token):
    raise ValueError(token)


def _finite(token):
    value = float(token)
    if not math.isfinite(value):
        raise CaseFileError(f"숫자 {token}는 너무 커서 읽을 수 없습니다. 글자로 쓰려면 큰따옴표로 감싸세요.")
    return value


def parse_value(text):
    """JSON when the cell is valid JSON, otherwise the text exactly as written. TRUE and FALSE are booleans: Excel
    writes a boolean cell so in CSV, and the same sheet must read alike as .xlsx and as .csv."""
    if text in ("TRUE", "FALSE"):
        return text == "TRUE"
    try:
        return json.loads(text, parse_constant=_reject, parse_float=_finite)
    except CaseFileError:
        raise
    except ValueError:
        return text


def _cell_value(number, text):
    try:
        return parse_value(text)
    except CaseFileError as error:
        raise CaseFileError(f"{number}행: {error}") from None


def parse_rows(rows, numbers=None):
    """Turn sheet rows into {"design": [...], "dev": [...], "final": [...]}, plus "design_validation" when used.

    `numbers` gives each row's number in the sheet when that is not its position (counted from 1)."""
    rows = [[cell if isinstance(cell, str) else "" for cell in row] for row in rows]
    numbers = list(numbers or range(1, len(rows) + 1))
    while rows and not any(cell.strip() for cell in rows[0]):
        rows.pop(0)
        numbers.pop(0)
    if not rows:
        raise CaseFileError("파일이 비어 있습니다.")
    columns = [_COLUMNS.get(re.sub(r"[\s_]", "", cell).lower()) for cell in rows[0]]
    for name in set(columns) - {None}:
        same = [rows[0][index].strip() for index, column in enumerate(columns) if column == name]
        if len(same) > 1:
            raise CaseFileError(f"첫 줄의 {', '.join(same)} 열은 같은 항목입니다. 하나만 남기세요.")
    missing = [name for key, name in (("split", "구역"), ("input", "입력")) if key not in columns]
    if missing:
        raise CaseFileError(f"첫 줄에 {', '.join(missing)} 열이 없습니다. 양식을 내려받아 그 열 이름을 그대로 쓰세요.")
    cases = {split: [] for split in SPLITS}
    seen = {}
    for number, row in zip(numbers[1:], rows[1:]):
        cell = {name: row[index] for index, name in enumerate(columns) if name and index < len(row)}
        if not any(value.strip() for value in cell.values()):
            continue
        split = _SPLIT_NAMES.get(re.sub(r"\s", "", cell.get("split", "")).lower())
        if split is None:
            raise CaseFileError(f"{number}행: 구역은 설계, 개발, 최종, 설계검증 중 하나여야 합니다 (지금 값: {cell.get('split', '')!r}).")
        if cell.get("input", "") == "":
            raise CaseFileError(f"{number}행: 입력이 비어 있습니다.")
        rows_of_split = cases.setdefault(split, [])
        case = {"id": cell.get("id", "").strip() or f"{split}-{len(rows_of_split) + 1}",
                "input": _cell_value(number, cell["input"])}
        if case["id"] in seen:
            raise CaseFileError(f"{number}행: 사례ID {case['id']!r}가 {seen[case['id']]}행과 겹칩니다.")
        seen[case["id"]] = number
        if cell.get("expected", "") != "":
            case["expected"] = _cell_value(number, cell["expected"])
        for name in ("review", "source_id", "scope"):
            if cell.get(name, "").strip():
                # A source ID is matched across splits, like the case ID it may name, and a scope is matched by name.
                case[name] = cell[name] if name == "review" else cell[name].strip()
        if cell.get("rejected", "") != "":
            if split not in ("design", "design_validation"):
                raise CaseFileError(f"{number}행: 반려출력은 설계, 설계검증 사례에만 쓸 수 있습니다.")
            case["rejected"] = [{"output": _cell_value(number, cell["rejected"]),
                                 **({"review": cell["rejected_review"]} if cell.get("rejected_review", "").strip() else {})}]
        elif cell.get("rejected_review", "").strip():
            raise CaseFileError(f"{number}행: 반려사유만 있고 반려출력이 없습니다.")
        rows_of_split.append(case)
    if not seen:
        raise CaseFileError("불러올 사례가 없습니다.")
    return cases


def parse_case_file(name, data):
    """Read an uploaded .csv or .xlsx in the case format."""
    lowered = name.lower()
    if lowered.endswith(".xlsx") or data[:2] == b"PK":
        return parse_rows(*_sheet_rows(data))
    if lowered.endswith(".xls"):
        raise CaseFileError("예전 엑셀 형식(.xls)은 읽지 못합니다. .xlsx나 CSV로 다시 저장하세요.")
    if lowered.endswith(".csv"):
        return parse_rows(read_csv(data))
    raise CaseFileError("CSV(.csv)나 엑셀(.xlsx) 파일을 올리세요.")
