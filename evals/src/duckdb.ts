import { DuckDBConnection, DuckDBInstance } from "@duckdb/node-api";

let _duckdb_db: DuckDBInstance | null = null;
export async function getDuckDBConn(): Promise<DuckDBConnection> {
  if (!_duckdb_db) {
    _duckdb_db = await DuckDBInstance.create(":memory:");
  }
  return _duckdb_db.connect();
}

export async function duckq(con: DuckDBConnection, sql: string) {
  const reader = await con.runAndReadAll(sql);
  return reader.getRowObjectsJS();
}
