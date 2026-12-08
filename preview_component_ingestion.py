
import oracledb
from config import get_config

config = get_config()
source = config.read_oracle

# Initialize Oracle Thick Mode
if oracledb.is_thin_mode():
    oracledb.init_oracle_client(
        lib_dir=source.client_lib_dir
    )

conn = oracledb.connect(
    user=source.user,
    password=source.password,
    dsn=source.dsn
)

try:
    cursor = conn.cursor()

    schema = config.components.schema.upper()
    header = config.components.header_table.upper()
    detail = config.components.detail_table.upper()

    print("Finding components with non-empty attachments...\n")

    sql = f"""
        SELECT
            h.component_id,
            h.name,
            h.status,
            h.module,
            COUNT(d.component_detail_id) AS attachment_count,
            SUM(DBMS_LOB.GETLENGTH(d.upload_document)) AS total_blob_bytes
        FROM {schema}.{header} h
        JOIN {schema}.{detail} d
          ON d.component_id = h.component_id
        WHERE d.upload_document IS NOT NULL
          AND DBMS_LOB.GETLENGTH(d.upload_document) > 0
        GROUP BY
            h.component_id,
            h.name,
            h.status,
            h.module
        ORDER BY attachment_count ASC, h.component_id
        FETCH FIRST 10 ROWS ONLY
    """

    cursor.execute(sql)

    rows = cursor.fetchall()

    if not rows:
        print("No components with non-empty attachments found.")
    else:
        for row in rows:
            component_id, name, status, module, count, size = row

            print("-" * 55)
            print("Component ID:", component_id)
            print("Name:", name)
            print("Status:", status)
            print("Module:", module)
            print("Attachments:", count)
            print(
                "Total size:",
                round((size or 0) / 1024, 2),
                "KB"
            )

finally:
    conn.close()

print("\nPreview completed. No source records were modified.")
