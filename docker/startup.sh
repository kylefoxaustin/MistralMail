#!/bin/bash
echo "========================================="
echo "MistralMail v2 - Personal Editorial AI"
echo "========================================="

echo ""
echo "1) Continue Training"
echo "2) Test Model"  
echo "3) Web Interface"
echo "4) Bash Shell"
echo ""
read -p "Select: " choice

case $choice in
    1) python3 /app/train_v2.py ;;
    2) python3 /app/test_model.py ;;
    3) python3 /app/web_app.py ;;
    4) exec bash ;;
    *) exec bash ;;
esac
