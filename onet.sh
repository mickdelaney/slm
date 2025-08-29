#!/usr/bin/env bash
# This script is intended to run from the /docker-entrypoint-initdb.d directory in a PostgreSQL Docker container.

set -eu 

SCRIPTS_DIR=/data

EXECUTE_SCRIPT="./execute-db.sh"

# Define the directory containing the SQL scripts
ONET_SCRIPTS_DIR="$SCRIPTS_DIR/onet/db_30_0_oracle"

# Log start of execution
echo "Starting to execute SQL scripts in directories $ONET_SCRIPTS_DIR"

# Iterate over each SQL file in the directory and execute it
for script in $(ls $ONET_SCRIPTS_DIR/*.sql | sort -V); do
    $EXECUTE_SCRIPT $script
done

echo "All scripts executed successfully."
