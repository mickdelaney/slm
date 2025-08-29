#!/usr/bin/env bash
# This script is intended to run from the /docker-entrypoint-initdb.d directory in a PostgreSQL Docker container.

set -eu 

if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <sql_script_file>"
    exit 1
fi

script="$1"

POSTGRES_DB=slm
POSTGRES_USER=slm_user
POSTGRES_PASSWORD=secret12345

echo "Executing $script... on Database: $POSTGRES_DB  with User: $POSTGRES_USER"
PGPASSWORD=$POSTGRES_PASSWORD psql -h $PGHOST -U $POSTGRES_USER -d $POSTGRES_DB -f "$script"
if [ $? -ne 0 ]; then
    echo "Error executing $script"
    exit 1
fi
echo "Finished executing $script."
