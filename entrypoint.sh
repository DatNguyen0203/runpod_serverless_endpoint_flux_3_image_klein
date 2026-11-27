#!/bin/bash
set -e

echo "Starting FLUX.3 Image Klein (distilled) serverless handler..."
exec python /app/handler.py
