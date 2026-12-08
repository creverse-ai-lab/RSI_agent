"""The case file format: the CSV and Excel templates and what an upload is read as."""
import io
import unittest
import zipfile

from rsi.casefile import (HEADERS, CaseFileError, parse_case_file, parse_rows, parse_value, read_xlsx, template_csv,
                          template_xlsx)


def workbook(sheet, shared=None):
    """An .xlsx as another program would write it: shared strings, typed cells, a phonetic run."""
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("xl/workbook.xml", f'<workbook xmlns="{main}" xmlns:r="{rel}"><sheets>'
                         '<sheet name="x" sheetId="7" r:id="rId9"/></sheets></workbook>')
        archive.writestr("xl/_rels/workbook.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                         '<Relationship Id="rId9" Target="worksheets/data.xml"/></Relationships>')
        archive.writestr("xl/worksheets/data.xml", f'<worksheet xmlns="{main}"><sheetData>{sheet}</sheetData></worksheet>')
        if shared is not None:
            archive.writestr("xl/sharedStrings.xml", f'<sst xmlns="{main}">{shared}</sst>')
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
    def empty_zip():
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr("readme.txt", "no workbook here")
        return data.getvalue()


if __name__ == "__main__":
    unittest.main()
