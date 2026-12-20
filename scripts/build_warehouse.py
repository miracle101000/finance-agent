import os

import duckdb

CSV_GLOB = os.environ.get(
    "CH_CSV_GLOB", "data/companies_house/BasicCompanyData-2026-12-19-part*_7.csv"
)
duckdb_con = duckdb.connect("data/processed/uk_regtech.duckdb")


def load_all_companies(duckdb_con):
    local_con = duckdb_con.cursor()
    table_name = "companies_house_entities"
    local_con.execute(f"""
                      CREATE OR REPLACE TABLE {table_name} AS
                      SELECT * FROM read_csv(
                      '{CSV_GLOB}', 
                      all_varchar=true,
                      null_padding=true,
                      strict_mode=false,
                      normalize_names=true,
                      union_by_name=true,
                      files_to_sniff = -1
                      );
                      """)
    duckdb_con.execute(f"SELECT * FROM {table_name}")
    print(duckdb_con.fetchone())


load_all_companies(duckdb_con)
