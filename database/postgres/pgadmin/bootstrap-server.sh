#!/bin/sh
set -eu

# Keep connection details in environment variables: no password is written to Git.
python3 - <<'PY'
import json
import os

server = {
    "Servers": {
        "1": {
            "Name": os.environ["POSTGRES_DB"],
            "Group": "Servers",
            "Host": "postgres",
            "Port": 5432,
            "MaintenanceDB": os.environ["POSTGRES_DB"],
            "Username": os.environ["POSTGRES_USER"],
            "PassFile": "/var/lib/pgadmin/.pgpass",
            "SSLMode": "prefer",
        }
    }
}

with open("/tmp/servers.json", "w", encoding="utf-8") as file:
    json.dump(server, file)
PY

printf 'postgres:5432:%s:%s:%s\n' "$POSTGRES_DB" "$POSTGRES_USER" "$POSTGRES_PASSWORD" > /tmp/pgpass
chmod 600 /tmp/pgpass
export PGADMIN_SERVER_JSON_FILE=/tmp/servers.json
export PGPASS_FILE=/tmp/pgpass

exec /entrypoint.sh
