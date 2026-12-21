"""The case file format: the CSV and Excel templates and what an upload is read as."""
import copy
import csv
import io
import json
import unittest
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

from rsi.casefile import (HEADERS, CaseFileError, parse_case_file, parse_rows, parse_value, read_xlsx, template_csv,
                          template_xlsx)
from rsi.workflow import validate_manifest

VALIDATED = json.loads((Path(__file__).resolve().parents[1] / "examples/contrast-validation.json").read_text())


def workbook(sheet, shared=None, styles=None, settings=""):
    """An .xlsx as another program would write it: shared strings, typed cells, a phonetic run, optional cell styles
    and workbook settings."""
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("xl/workbook.xml", f'<workbook xmlns="{main}" xmlns:r="{rel}">{settings}<sheets>'
                         '<sheet name="x" sheetId="7" r:id="rId9"/></sheets></workbook>')
        archive.writestr("xl/_rels/workbook.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                         '<Relationship Id="rId9" Target="worksheets/data.xml"/></Relationships>')
        archive.writestr("xl/worksheets/data.xml", f'<worksheet xmlns="{main}"><sheetData>{sheet}</sheetData></worksheet>')
        if shared is not None:
            archive.writestr("xl/sharedStrings.xml", f'<sst xmlns="{main}">{shared}</sst>')
        if styles is not None:
            archive.writestr("xl/styles.xml", styles if styles.startswith("<?") else f'<styleSheet xmlns="{main}">{styles}</styleSheet>')
    return data.getvalue()


class TemplateTest(unittest.TestCase):
    def test_both_templates_carry_the_same_format_and_read_back_identically(self):
        text = template_csv().decode("utf-8-sig")
        self.assertTrue(template_csv().startswith(b"\xef\xbb\xbf"))  # Excel needs the mark to read Korean
        self.assertEqual(text.splitlines()[0], ",".join(HEADERS))
        from_csv = parse_case_file("rsi-cases.csv", template_csv())
        from_xlsx = parse_case_file("rsi-cases.xlsx", template_xlsx())
        self.assertEqual(from_csv, from_xlsx)
        self.assertEqual({split: [case["id"] for case in rows] for split, rows in from_csv.items()},
                         {"design": ["golden-1"], "dev": ["fail-1", "ok-1"], "final": ["check-1"]})
        self.assertEqual(from_csv["dev"][0], {"id": "fail-1", "input": {"text": "  Blue Door"}, "expected": "Blue Door",
                                              "review": "앞쪽 공백이 그대로 남아 있음"})
        self.assertNotIn("review", from_csv["dev"][1])
        with zipfile.ZipFile(io.BytesIO(template_xlsx())) as archive:
            self.assertIn("xl/worksheets/sheet2.xml", archive.namelist())  # the sheet that explains the columns
        self.assertEqual(read_xlsx(template_xlsx())[0], list(HEADERS))

    def test_cells_follow_the_same_value_rule_as_the_form(self):
        self.assertEqual([parse_value(text) for text in ('{"a": 1}', "[1, 2]", "12", "true", "null", '"12"', "hello", " x ", "NaN")],
                         [{"a": 1}, [1, 2], 12, True, None, "12", "hello", " x ", "NaN"])

    def test_csv_booleans_read_like_excel_boolean_cells(self):
        # Excel saves a boolean cell to CSV as TRUE or FALSE; only those exact words are booleans.
        text = '구역,입력,기대값\r\n개발,TRUE,FALSE\r\n개발,"""TRUE""",true\r\n개발,True,FALSE \r\n'
        self.assertEqual([(case["input"], case["expected"]) for case in parse_case_file("b.csv", text.encode())["dev"]],
                         [(True, False), ("TRUE", True), ("True", "FALSE ")])
        sheet = ('<row r="1"><c r="A1" t="inlineStr"><is><t>구역</t></is></c><c r="B1" t="inlineStr"><is><t>입력</t></is></c></row>'
                 '<row r="2"><c r="A2" t="inlineStr"><is><t>개발</t></is></c><c r="B2" t="b"><v>1</v></c></row>')
        self.assertEqual(parse_case_file("b.xlsx", workbook(sheet))["dev"][0]["input"], True)


class ParseTest(unittest.TestCase):
    def test_headers_split_names_blank_ids_and_optional_columns(self):
        rows = [[], ["Split", " ID ", "input", "Expected", "review", "source_id", "메모"],
                ["dev", "", "a", "", "", "s1", "ignored"], ["개발", "", "12", "13", "틀림", "", ""],
                ["", "", "", "", "", "", ""], ["최종 확인", "f", '"12"', "", "", "", ""], ["골든", "g", "x", "y", "", "", ""]]
        cases = parse_rows(rows)
        self.assertEqual(cases["dev"], [{"id": "dev-1", "input": "a", "source_id": "s1"},
                                        {"id": "dev-2", "input": 12, "expected": 13, "review": "틀림"}])
        self.assertEqual((cases["final"], cases["design"]), ([{"id": "f", "input": "12"}], [{"id": "g", "input": "x", "expected": "y"}]))

    def test_errors_name_the_row_and_the_fix(self):
        problems = {
            "파일이 비어": [],
            "구역 열이 없습니다": [["id", "input"], ["a", "b"]],
            "구역, 입력 열이 없습니다": [["id"], ["a"]],
            "2행: 구역은": [["구역", "입력"], ["운영", "x"]],
            "3행: 입력이 비어": [["구역", "입력", "기대값"], ["개발", "x", ""], ["개발", "", "y"]],
            "3행: 사례ID 'a'가 2행과 겹칩니다": [["구역", "사례ID", "입력"], ["개발", "a", "x"], ["최종", "a", "y"]],
            "불러올 사례가 없습니다": [["구역", "입력"], ["", ""]],
        }
        for message, rows in problems.items():
            with self.subTest(message=message), self.assertRaisesRegex(CaseFileError, message):
                parse_rows(rows)
        for name, data, message in (("a.xls", b"x", "예전 엑셀"), ("a.txt", b"x", "CSV"), ("a.xlsx", b"not a zip", "읽을 수 없습니다"),
                                    ("a.csv", b"\xff\xfe\x00\x81", "인코딩")):
            with self.subTest(name=name), self.assertRaisesRegex(CaseFileError, message):
                parse_case_file(name, data)

    def test_csv_saved_by_korean_excel_and_quoted_cells(self):
        text = '구역,사례ID,입력,기대값\r\n개발,a,"줄1\n줄2, 쉼표","따옴표 "" 포함"\r\n최종,b,끝,\r\n'
        expected = {"design": [], "dev": [{"id": "a", "input": "줄1\n줄2, 쉼표", "expected": '따옴표 " 포함'}],
                    "final": [{"id": "b", "input": "끝"}]}
        self.assertEqual(parse_case_file("c.csv", text.encode("cp949")), expected)
        self.assertEqual(parse_case_file("c.CSV", text.encode("utf-8")), expected)

    def test_workbooks_from_other_programs(self):
        shared = ("<si><t>구역</t></si><si><t>입력</t></si><si><t>기대값</t></si><si><t>개발</t></si>"
                  "<si><r><t>두 </t></r><r><t>조각</t></r><rPh><t>ふりがな</t></rPh></si>")
        sheet = ('<row r="1"><c r="A1" t="s"><v>0</v></c><c r="C1" t="s"><v>1</v></c><c r="D1" t="s"><v>2</v></c></row>'
                 '<row r="2"><c r="A2" t="s"><v>3</v></c><c r="C2" t="s"><v>4</v></c><c r="D2"><v>42</v></c></row>'
                 '<row r="3"><c r="A3" t="s"><v>3</v></c><c r="C3" t="str"><v>식의 결과</v></c><c r="D3" t="b"><v>1</v></c></row>')
        cases = parse_case_file("other.xlsx", workbook(sheet, shared))
        self.assertEqual(cases["dev"], [{"id": "dev-1", "input": "두 조각", "expected": 42},
                                        {"id": "dev-2", "input": "식의 결과", "expected": True}])
        with self.assertRaisesRegex(CaseFileError, "형식이 올바르지"):
            parse_case_file("x.xlsx", workbook('<!DOCTYPE a [<!ENTITY b "c">]>'))
        with self.assertRaisesRegex(CaseFileError, "첫 시트"):
            parse_case_file("x.xlsx", template_xlsx()[:0] + self.empty_zip())

    @staticmethod
    def sheet_rows(manifest):
        """The labelled splits of a manifest as case-file rows, 설계검증 written with a space as people type it."""
        names = {"design": "설계", "design_validation": "설계 검증", "dev": "개발", "final": "최종"}
        rows = [list(HEADERS)]
        for split, name in names.items():
            for case in manifest[split]:
                rejected = case.get("rejected", [{}])[0]
                rows.append([name, case["id"], json.dumps(case["input"], ensure_ascii=False), case["expected"], "",
                             rejected.get("output", ""), rejected.get("review", "")])
        return rows

    def test_design_validation_rows_reach_the_manifest_checks_from_csv_and_xlsx(self):
        rows = self.sheet_rows(VALIDATED)
        text = io.StringIO()
        csv.writer(text).writerows(rows)
        sheet = "".join(f'<row r="{n}">' + "".join(f'<c r="{chr(65 + i)}{n}" t="inlineStr"><is><t>{escape(v)}</t></is></c>'
                                                     for i, v in enumerate(row) if v) + "</row>" for n, row in enumerate(rows, 1))
        for name, data in (("v.csv", text.getvalue().encode("utf-8")), ("v.xlsx", workbook(sheet))):
            with self.subTest(name=name):
                cases = parse_case_file(name, data)
                self.assertEqual(cases, {split: VALIDATED[split] for split in ("design", "dev", "final", "design_validation")})
                manifest = {**copy.deepcopy(VALIDATED), **cases}
                validate_manifest(manifest)
                # The shared checks still judge the uploaded validation cases.
                manifest["design_validation"][1]["input"] = manifest["design"][0]["input"]
                with self.assertRaisesRegex(ValueError, "across evaluation splits"):
                    validate_manifest(manifest)
                del manifest["design_validation"][1]
                with self.assertRaisesRegex(ValueError, "at least 2 original cases"):
                    validate_manifest(manifest)
        legacy = parse_rows([row for row in rows if row[0] != "설계 검증"])
        self.assertNotIn("design_validation", legacy)
        self.assertNotIn("design_validation", parse_case_file("t.xlsx", template_xlsx()))
        unlabelled = parse_rows([["구역", "사례ID", "입력", "반려출력"], ["design_validation", "v", "x", "y"], ["설계검증", "w", "z", "q"]])
        with self.assertRaisesRegex(ValueError, "needs a reference"):
            validate_manifest({**copy.deepcopy(VALIDATED), "design_validation": unlabelled["design_validation"]})

    def test_rejected_outputs_stay_with_design_and_validation_ids_stay_unique(self):
        for message, rows in {
            "2행: 반려출력은 설계, 설계검증 사례에만": [["구역", "입력", "기대값", "반려출력"], ["개발", "x", "y", "z"]],
            "3행: 사례ID 'a'가 2행과 겹칩니다": [["구역", "사례ID", "입력"], ["설계", "a", "x"], ["설계검증", "a", "y"]],
        }.items():
            with self.subTest(message=message), self.assertRaisesRegex(CaseFileError, message):
                parse_rows(rows)

    def test_two_headers_for_one_field_an_infinite_number_and_a_padded_source_are_caught(self):
        for message, rows in {
            "입력, input": [["구역", "입력", "input"], ["설계", "first", "second"]],
            "3행: .*1e400": [["구역", "입력", "기대값"], ["설계", "x", "1"], ["설계", "y", "[1e400]"]],
        }.items():
            with self.subTest(message=message), self.assertRaisesRegex(CaseFileError, message):
                parse_rows(rows)
        cases = parse_rows([["구역", "입력", "source_id", "scope", "검수의견"], ["개발", "x", " doc-1 ", " billing ", " kept "]])
        self.assertEqual({key: cases["dev"][0][key] for key in ("source_id", "scope", "review")},
                         {"source_id": "doc-1", "scope": "billing", "review": " kept "})

    def test_workbook_rows_keep_their_sheet_numbers_and_only_filled_rows_count(self):
        shared = "<si><t>구역</t></si><si><t>입력</t></si><si><t>개발</t></si><si><t>운영</t></si>"
        head = '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>'
        good = '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2" t="s"><v>3</v></c></row>'
        with self.assertRaisesRegex(CaseFileError, "^5행"):
            parse_case_file("x.xlsx", workbook(head + good + '<row r="5"><c r="A5" t="s"><v>3</v></c><c r="B5" t="s"><v>3</v></c></row>', shared))
        styled = "".join(f'<row r="{n}"><c r="A{n}" s="1"/></row>' for n in range(3, 2600))
        self.assertEqual(len(parse_case_file("x.xlsx", workbook(head + good + styled, shared))["dev"]), 1)
        for index in ("99", "x", "-1"):
            with self.subTest(index=index), self.assertRaisesRegex(CaseFileError, "엑셀"):
                parse_case_file("x.xlsx", workbook(head + f'<row r="2"><c r="A2" t="s"><v>{index}</v></c></row>', shared))

    def test_date_cells_read_as_iso_text_and_numbers_stay_numbers(self):
        styles = ('<numFmts count="4"><numFmt numFmtId="164" formatCode="yyyy\\-mm\\-dd"/>'
                  '<numFmt numFmtId="165" formatCode="0.0&quot; d&quot;"/><numFmt numFmtId="166" formatCode="[Red]0.00;[Blue]-0.00"/>'
                  '<numFmt numFmtId="167" formatCode="General"/></numFmts>'
                  '<cellXfs count="8"><xf numFmtId="0"/><xf numFmtId="14"/><xf numFmtId="164"/><xf numFmtId="22"/>'
                  '<xf numFmtId="21"/><xf numFmtId="165"/><xf numFmtId="166"/><xf numFmtId="167"/></cellXfs>')
        head = '<row r="1"><c r="A1" t="inlineStr"><is><t>구역</t></is></c><c r="B1" t="inlineStr"><is><t>입력</t></is></c></row>'

        def cells(*values):
            return head + "".join(f'<row r="{n}"><c r="A{n}" t="inlineStr"><is><t>개발</t></is></c><c r="B{n}"{attrs}><v>{v}</v></c></row>'
                                  for n, (attrs, v) in enumerate(values, 2))
        rows = cells(('', 45292), (' s="1"', 45292), (' s="2" t="n"', 45322), (' s="3"', 45292.75), (' s="4"', 0.5),
                     (' s="5"', 3), (' s="6"', 2.5), (' s="7"', 7), (' s="1"', 1), (' s="1"', 61), (' s="4"', 0.99999999))
        inputs = [case["input"] for case in parse_case_file("d.xlsx", workbook(rows, styles=styles))["dev"]]
        # A plain number, a quoted "d" and a [Red] section stay numbers; built-in and custom date formats become text.
        self.assertEqual(inputs, [45292, "2024-01-01", "2024-01-31", "2024-01-01T18:00:00", "12:00:00", 3, 2.5, 7,
                                  "1900-01-01", "1900-03-01", "23:59:59"])
        for setting in ('<workbookPr date1904="1"/>', '<workbookPr date1904="true"/>'):
            with self.subTest(setting=setting):
                cases = parse_case_file("d.xlsx", workbook(cells((' s="1"', 1), (' s="1"', 43830)), styles=styles,
                                                           settings=setting))
                self.assertEqual([case["input"] for case in cases["dev"]], ["1904-01-02", "2024-01-01"])
        # Without usable styles the cells read as numbers, as they did before.
        for broken in (None, "<styleSheet", '<?xml version="1.0"?><!DOCTYPE a><a/>', "<cellXfs><xf numFmtId=\"x\"/></cellXfs>"):
            with self.subTest(styles=broken):
                cases = parse_case_file("d.xlsx", workbook(cells((' s="1"', 45292)), styles=broken))
                self.assertEqual(cases["dev"][0]["input"], 45292)
        for bad in ("-1", "1e300", "x"):
            with self.subTest(serial=bad), self.assertRaisesRegex(CaseFileError, "^3행: 날짜 칸의 값"):
                parse_case_file("d.xlsx", workbook(cells(('', 1), (' s="1"', bad)), styles=styles))

    @staticmethod
    def empty_zip():
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr("readme.txt", "no workbook here")
        return data.getvalue()


if __name__ == "__main__":
    unittest.main()
