#!/bin/bash
docker run -it --gpus all -p 8081:8081 \
  --name mistralmail \
  mistralmail-v2
