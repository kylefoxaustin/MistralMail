#!/bin/bash
echo "Building MistralMail v2 Docker container..."
docker build -f docker/Dockerfile -t mistralmail-v2 .
echo "Build complete! Run with: ./run.sh"
