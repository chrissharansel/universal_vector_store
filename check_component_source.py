
import oracledb
from config import get_config

config = get_config()

# Initialize Thick mode
if oracledb.is_thin_mode():
    oracledb.init_oracle_client(
        lib_dir=config.read_oracle.client_lib_dir
    )

print("Configured component schema:", config.components.schema)

expected_tables = [
    "DOY_PMS_REUSABLE_COMPONENTS",
    "DOY_PMS_REUSABLE_COMP_DET"
]

expected_columns = {
    "DOY_PMS_REUSABLE_COMPONENTS": [
        "COMPONENT_ID",
        "PROJECT_ID",
        "STATUS",
        "NAME",
        "DESCRIPTION",
        "TYPE",
        "MODULE",
        "KEYWORDS"
    ],
    "DOY_PMS_REUSABLE_COMP_DET": [
        "COMPONENT_DETAIL_ID",
        "COMPONENT_ID",
        "FILE_NAME",
        "MIME_TYPE",
        "UPLOAD_DOCUMENT",
        "STATUS"
    ]
}

conn = oracledb.connect(
    user=config.read_oracle.user,
    password=config.read_oracle.password,
    dsn=config.read_oracle.dsn
)

try:
    cursor = conn.cursor()

    print("\nChecking source tables...\n")

    cursor.execute("""
        SELECT OWNER, TABLE_NAME
        FROM ALL_TABLES
        WHERE TABLE_NAME IN (
            'DOY_PMS_REUSABLE_COMPONENTS',
            'DOY_PMS_REUSABLE_COMP_DET'
        )
        ORDER BY OWNER, TABLE_NAME
    """)

    tables = cursor.fetchall()

    if not tables:
        print("No matching tables found in ALL_TABLES.")

    for owner, table_name in tables:

        print(f"\nTABLE: {owner}.{table_name}")

        cursor.execute("""
            SELECT COLUMN_NAME, DATA_TYPE
            FROM ALL_TAB_COLUMNS
            WHERE OWNER = :owner
              AND TABLE_NAME = :table_name
            ORDER BY COLUMN_ID
        """, owner=owner, table_name=table_name)

        columns = {
            row[0]: row[1]
            for row in cursor.fetchall()
        }

        for column, datatype in columns.items():
            print(f"  {column}: {datatype}")

        missing = [
            column
            for column in expected_columns[table_name]
            if column not in columns
        ]

        if missing:
            print("  MISSING EXPECTED COLUMNS:", missing)
        else:
            print("  All expected columns are present.")

        # Read-only record count
        cursor.execute(
            f'SELECT COUNT(*) FROM "{owner}"."{table_name}"'
        )

        print("  Record count:", cursor.fetchone()[0])

finally:
    conn.close()

print("\nSource verification completed.")
