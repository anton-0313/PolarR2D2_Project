#!/bin/bash
# 监控数据预处理进度

INPUT_DIR="/mnt/d/1_MuchData_New/trichromatic/denoised"
OUTPUT_DIR="/mnt/d/1_MuchData_New/trichromatic/stokes_processed"

TOTAL=$(ls "$INPUT_DIR"/*.npy 2>/dev/null | wc -l)
PROCESSED=$(ls "$OUTPUT_DIR"/*.npy 2>/dev/null | wc -l)

echo "数据预处理进度监控"
echo "===================="
echo "总文件数: $TOTAL"
echo "已处理: $PROCESSED"
echo "进度: $(awk "BEGIN {printf \"%.1f\", ($PROCESSED/$TOTAL)*100}")%"
echo ""
echo "预计剩余时间: $(awk "BEGIN {printf \"%.1f\", (($TOTAL-$PROCESSED)*10)/3600}") 小时"
