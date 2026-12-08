
import traceback
import oracledb

from config import get_config

config = get_config()

# Initialize Thick mode only once
client_dir = config.oracle.client_lib_dir

try:
    if oracledb.is_thin_mode():
        if not client_dir:
            raise RuntimeError(
                "ORACLE_CLIENT_LIB_DIR is missing"
            )

        oracledb.init_oracle_client(
            lib_dir=client_dir
        )

    print("Thick mode:", not oracledb.is_thin_mode())

except Exception:
    traceback.print_exc()
    raise


def print_error(exc):
    print("Exception:", type(exc).__name__)
    print("Message:", str(exc))
    print("Arguments:", exc.args)

    for arg in exc.args:
        print("Oracle error details:", getattr(arg, "message", None))
        print("Oracle error code:", getattr(arg, "code", None))

    traceback.print_exc()


def test_database(name, cfg):

    print("\n" + "=" * 55)
    print("DATABASE:", name)
    print("DSN:", cfg.dsn)
    print("=" * 55)

    # Test 1: Direct connection
    print("\nTEST 1: Direct connection")

    try:
        conn = oracledb.connect(
            user=cfg.user,
            password=cfg.password,
            dsn=cfg.dsn
        )

        with conn.cursor() as cursor:
            cursor.execute("SELECT 1 FROM dual")
            print("Direct connection:", cursor.fetchone())

        conn.close()

    except Exception as exc:
        print_error(exc)

    # Test 2: Connection pool
    print("\nTEST 2: Connection pool")

    pool = None

    try:
        pool = oracledb.create_pool(
            user=cfg.user,
            password=cfg.password,
            dsn=cfg.dsn,
            min=1,
            max=2,
            increment=1
        )

        print("Pool created:", pool)

        conn = pool.acquire()

        print("Pool acquired connection")

        with conn.cursor() as cursor:
            cursor.execute("SELECT 1 FROM dual")
            print("Pool query:", cursor.fetchone())

        pool.release(conn)

        print("Pool connection released")

    except Exception as exc:
        print_error(exc)

    finally:
        if pool:
            try:
                pool.close(force=True)
            except Exception:
                traceback.print_exc()


test_database("DESTINATION", config.oracle)
test_database("SOURCE", config.read_oracle)
