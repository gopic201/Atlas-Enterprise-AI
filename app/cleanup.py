import psycopg
from app.config import settings

with psycopg.connect(settings().database_url, autocommit=True) as conn:
    cur = conn.execute(
        "DELETE FROM documents WHERE status IN (%s, %s)",
        ("pending", "failed"),
    )
    print("Deleted:", cur.rowcount)
