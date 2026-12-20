"""Generate sample data so the repo is runnable without the real datasets.

Writes:
  data/companies_house/sample-companies.csv   — ~30 rows, real CH header
  data/pdfs/sample-companies-house-guide.pdf — numbered sections (incl. a
      "1.15" section so the hybrid-search fix is demonstrable)
  data/pdfs/sample-annual-report.pdf         — small report-style PDF

Then:  CH_CSV_GLOB='data/companies_house/sample-companies.csv' \
       .venv/bin/python scripts/build_warehouse.py
       .venv/bin/python scripts/index_pdfs.py   # after setting PDFS to samples
"""

import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

COLUMNS = [
    "CompanyName", "CompanyNumber", "RegAddress.AddressLine1",
    "RegAddress.PostTown", "RegAddress.County", "RegAddress.Country",
    "RegAddress.PostCode", "CompanyCategory", "CompanyStatus",
    "CountryOfOrigin", "DissolutionDate", "IncorporationDate",
    "SICCode.SicText_1", "URI",
]

POST_TOWNS = ["LONDON", "MANCHESTER", "BIRMINGHAM", "LEEDS", "BRISTOL",
              "EDINBURGH", "CARDIFF", "GLASGOW", "LIVERPOOL", "SHEFFIELD"]
STATUSES = ["Active", "Active", "Active", "Dissolved", "Liquidation"]
CATEGORIES = ["Private Limited Company", "PLC", "LLP", "PRI/LBG/NSC"]
SICS = ["62020 - Information technology consultancy",
        "64205 - Activities of financial services holding companies",
        "70229 - Management consultancy activities",
        "82990 - Other business support service activities",
        "74990 - Non-trading company"]


def write_sample_csv() -> Path:
    path = ROOT / "data/companies_house/sample-companies.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(30):
        town = random.choice(POST_TOWNS)
        status = random.choice(STATUSES)
        dissolved = status == "Dissolved"
        rows.append({
            "CompanyName": f"SAMPLECO {i + 1:03d} LIMITED",
            "CompanyNumber": f"{10000000 + i:08d}",
            "RegAddress.AddressLine1": f"{i + 1} Example Street",
            "RegAddress.PostTown": town,
            "RegAddress.County": "GREATER LONDON" if town == "LONDON" else town,
            "RegAddress.Country": "ENGLAND" if town != "EDINBURGH" else "SCOTLAND",
            "RegAddress.PostCode": f"EC{i % 4 + 1}A {i % 9 + 1}AB",
            "CompanyCategory": random.choice(CATEGORIES),
            "CompanyStatus": status,
            "CountryOfOrigin": "United Kingdom",
            "DissolutionDate": f"0{i % 9 + 1}/01/2024" if dissolved else "",
            "IncorporationDate": f"0{i % 9 + 1}/03/20{10 + i % 14}",
            "SICCode.SicText_1": random.choice(SICS),
            "URI": f"http://data.companieshouse.gov.uk/doc/company/{10000000 + i:08d}",
        })
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return path


def _pdf(title: str, sections: list[tuple[str, str]]) -> "FPDF":
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.multi_cell(0, 10, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(5)
    for head, body in sections:
        pdf.set_font("Helvetica", "B", 13)
        pdf.multi_cell(0, 8, head, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 6, body, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(4)
    return pdf


def write_sample_pdfs() -> list[Path]:
    out_dir = ROOT / "data/pdfs"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    guide = _pdf("Companies House - Registrar's Guide (Sample)", [
        ("1.1 Purpose", "This sample document mirrors the structure of Companies House "
                        "guidance for testing the agent's document search."),
        ("1.14 Financial reporting", "Companies must file accounts annually. Small "
                                     "companies may file abridged or filleted accounts."),
        ("1.15 Financial instruments", "Section 1.15 covers the disclosure of financial "
                                       "instruments held by a company, including derivatives, "
                                       "loan notes and convertible securities. Directors must "
                                       "disclose valuation methods and risk exposures in the "
                                       "notes to the accounts."),
        ("1.16 Penalties", "Failure to disclose under section 1.15 may result in civil "
                           "penalties and, in serious cases, prosecution of officers."),
    ])
    p = out_dir / "sample-registrars-guide.pdf"
    guide.output(str(p))
    paths.append(p)

    report = _pdf("SampleCo Holdings Ltd - Annual Report (Sample)", [
        ("Strategic report", "SampleCo Holdings Ltd is a private limited company "
                             "incorporated in England and Wales."),
        ("Principal activities", "The principal activity of the group is the provision "
                                 "of information technology consultancy services."),
        ("Directors' responsibilities", "The directors are responsible for preparing the "
                                        "annual report and financial statements in accordance "
                                        "with applicable law and regulations."),
    ])
    p = out_dir / "sample-annual-report.pdf"
    report.output(str(p))
    paths.append(p)

    return paths


if __name__ == "__main__":
    csv_path = write_sample_csv()
    pdf_paths = write_sample_pdfs()
    print(f"CSV : {csv_path}")
    for p in pdf_paths:
        print(f"PDF : {p}")
    print("\nNext:")
    print("  CH_CSV_GLOB='data/companies_house/sample-companies.csv' \\")
    print("      .venv/bin/python scripts/build_warehouse.py")
