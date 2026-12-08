#!/bin/bash
# Run a jobs file with N parallel workers; prints START/END markers.
JOBS=$1; N=$2
echo "START $(date +%T) $(wc -l < $JOBS) jobs, $N workers"
xargs -P $N -I{} bash -c '{}' < $JOBS
echo "END $(date +%T)"
