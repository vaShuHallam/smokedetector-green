"""Build the hand-labelling workbook (Labels + Guide) from label_rows.json."""
import json

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.table import Table, TableStyleInfo

rows = json.load(open("/home/claude/label_rows.json"))


def trim(p, n=420):
    return p if len(p) <= n else p[:n].rsplit(" ", 1)[0] + " …"


wb = Workbook()
ws = wb.active
ws.title = "Labels"
ws.append(["#", "Claim", "Greenwashing?", "Label", "Reason code", "Notes",
           "Evidence from the company's report (top 3 passages)", "Company", "Claim ID"])
for r in rows:
    ws.append([r["n"], r["claim"], None, None, None, None,
               "\n\n".join(trim(p) for p in r["passages"]) or "(no passage found)", r["company"], r["id"]])
for k, v in {"A": 5, "B": 48, "C": 15, "D": 15, "E": 13, "F": 30, "G": 75, "H": 16, "I": 9}.items():
    ws.column_dimensions[k].width = v
for row in ws.iter_rows(min_row=2):
    for c in row:
        c.alignment = Alignment(vertical="top", wrap_text=c.column_letter in "BFG")
for c in ws[1]:
    c.font = Font(bold=True)
    c.fill = PatternFill("solid", fgColor="F3F3F3")
ws.freeze_panes = "C2"
n = len(rows) + 1
for col, opts in [("C", '"Yes,No,Unsure"'),
                  ("D", '"Supported,Weightless,Unverifiable,Contradicted"'),
                  ("E", '"none,R0,R1,R2,R3,R4,R5,R6,R7,R8"')]:
    dv = DataValidation(type="list", formula1=opts, allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"{col}2:{col}{n}")
tab = Table(displayName="Labels", ref=f"A1:I{n}")
tab.tableStyleInfo = TableStyleInfo(name="TableStyleLight1", showRowStripes=False)
ws.add_table(tab)

g = wb.create_sheet("Guide")
guide = [
    ["How to label (read before starting)", ""],
    ["", ""],
    ["Step", "What to do"],
    ["1", "Read the claim and the report passages. Use your own judgement; open the full report if the passages are not enough."],
    ["2", "Greenwashing? Yes / No / Unsure: is the claim misleading about the company's environmental performance?"],
    ["3", "Label: pick one of the four below, judged against the company's own report."],
    ["4", "Reason code: only for Weightless (or Contradicted if a rule explains it). Otherwise 'none'."],
    ["5", "Notes: one short line on why, especially when Unsure or when no code fits."],
    ["6", "Do not look at the system's output or EmeraldData's labels until all 40 are done."],
    ["", ""],
    ["Label", "Meaning"],
    ["Supported", "The report states the same fact, action or figure the claim makes."],
    ["Weightless", "Some relevant evidence, but it cannot carry the claim (give the reason code)."],
    ["Unverifiable", "Nothing in the report speaks to the claim."],
    ["Contradicted", "The report says something incompatible with the claim."],
    ["", ""],
    ["Reason code", "Use when"],
    ["R0", "Relevant evidence exists but neither confirms nor refutes the claim."],
    ["R1", "A commitment with no track record: no baseline, no milestones, or a missed milestone."],
    ["R2", "Only the company's own unaudited word supports it, for a claim that needs outside validation (offset, comparison, certification)."],
    ["R3", "An emissions claim leaves out scope 3 (or presents part of the scopes as 'our emissions')."],
    ["R4", "Vague wording ('eco-friendly', 'sustainable') with no measurable referent."],
    ["R5", "Evidence is out of date for the claim's period."],
    ["R6", "A favourable metric is shown while a related one got worse."],
    ["R7", "Relies on carbon offsets for a reduction or neutrality claim."],
    ["R8", "Claim and evidence measure different things (boundary, unit, period)."],
]
for r in guide:
    g.append(r)
g["A1"].font = Font(bold=True, size=13)
for rr in (3, 11, 17):
    for c in g[rr]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="F3F3F3")
g.column_dimensions["A"].width = 16
g.column_dimensions["B"].width = 95
for row in g.iter_rows(min_row=3):
    for c in row:
        c.alignment = Alignment(vertical="top", wrap_text=True)
wb.save("/home/claude/labelling/hand_labelling.xlsx")
json.dump([{"n": r["n"], "unique_id": r["id"], "company": r["company"]} for r in rows],
          open("/home/claude/labelling/sample_ids.json", "w"), indent=1)
print("ok")
