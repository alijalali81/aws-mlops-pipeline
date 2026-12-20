#!/usr/bin/env bash
# Send a sample MNIST image to the deployed Chalice API.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_PATH="${1:-${SCRIPT_DIR}/../source/sample_5.png}"

if [[ -n "${CHALICE_URL:-}" ]]; then
  URL="${CHALICE_URL}"
else
  URL="$(chalice url)"
fi

PAYLOAD="$(python3 -c '
import base64, json, sys
with open(sys.argv[1], "rb") as fh:
    print(json.dumps({"data": base64.b64encode(fh.read()).decode()}))
' "${IMAGE_PATH}")"

echo "POST ${URL}"
curl -sS -X POST "${URL}" \
  -H "Content-Type: application/json" \
  -d "${PAYLOAD}" | python3 -m json.tool
