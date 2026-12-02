#!/usr/bin/env bash

INPUT_DIR="$HOME/Desktop/HDD5TB/Study_VCU/fall_2026/project/dataset/archive/pcap"
ARGUS_DIR="$HOME/Desktop/HDD5TB/Study_VCU/fall_2026/project/dataset/archive/argus_all"
CSV_DIR="$HOME/Desktop/HDD5TB/Study_VCU/fall_2026/project/dataset/archive/features_csv"

mkdir -p "$ARGUS_DIR"
mkdir -p "$CSV_DIR"

fields=(
seq dur runtime mean sum min max
proto stos dtos sdsb ddsb
sttl dttl shops dhops cause
pkts spkts dpkts bytes sbytes dbytes offset
smeansz dmeansz
load sload dload
loss sloss dloss ploss
sgap dgap
rate srate drate
state swin dwin svid dvid
stcpb dtcpb tcprtt synack ackdat
)

while IFS= read -r -d '' file
do
    filename=$(basename "$file")
    name="${filename%.*}"

    argus_file="$ARGUS_DIR/${name}.argus"
    csv_file="$CSV_DIR/${name}.csv"

    echo "========================================"
    echo "Processing: $filename"

    rm -f "$argus_file"

    if ! argus -Z -r "$file" -w "$argus_file"; then
        echo "FAILED Argus: $filename"
        continue
    fi

    if ! ra -M noman -n -c , \
        -r "$argus_file" \
        -s "${fields[@]}" \
        > "$csv_file"
    then
        echo "FAILED CSV: $filename"
        continue
    fi

    rows=$(($(wc -l < "$csv_file") - 1))

    echo "Created: $csv_file"
    echo "Flows:   $rows"

done < <(
    find "$INPUT_DIR" -maxdepth 1 -type f \
    \( -iname "*.pcap" -o -iname "*.pcapng" \) \
    -print0 | sort -z
)

echo
echo "DONE"
