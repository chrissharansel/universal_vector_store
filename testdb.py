import oracledb
from config import get_config

config = get_config()

# Initialize Oracle Thick Mode before opening connections
client_path = config.oracle.client_lib_dir

if not client_path:
    raise RuntimeError(
        "ORACLE_CLIENT_LIB_DIR is missing from .env"
    )

oracledb.init_oracle_client(
    lib_dir=client_path
)

print("Oracle Thick Mode:", not oracledb.is_thin_mode())


def test_connection(name, oracle_config):

    print(f"\nTesting {name} database...")

    try:
        connection = oracledb.connect(
            user=oracle_config.user,
            password=oracle_config.password,
            dsn=oracle_config.dsn
        )

        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                SYS_CONTEXT('USERENV', 'DB_NAME'),
                SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA')
            FROM dual
        """)

        result = cursor.fetchone()

        print(f"{name}: CONNECTED")
        print("Database:", result[0])
        print("Schema:", result[1])

        cursor.close()
        connection.close()

    except Exception as error:
        print(f"{name}: FAILED")
        print("Error:", error)


test_connection(
    "SOURCE",
    config.read_oracle
)

test_connection(
    "DESTINATION",
    config.oracle
)