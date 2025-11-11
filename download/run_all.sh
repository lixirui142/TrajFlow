#!/bin/bash


# --- PREPARATION ---
# 1. Ensure the download script is executable
chmod +x ./super_download.sh


echo "Starting full download process..."

# --- EXECUTE BATCHES IN SEQUENCE ---

# Each line will run *and wait* for completion before the next line runs.
./super_download.sh 1 8
./super_download.sh 9 16
./super_download.sh 17 24
./super_download.sh 25 32

echo "All download batches complete."