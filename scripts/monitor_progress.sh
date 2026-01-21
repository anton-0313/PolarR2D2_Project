#!/bin/bash
# 实时监控数据预处理进度

INPUT_DIR="/mnt/d/1_MuchData_New/trichromatic/denoised"
OUTPUT_DIR="/mnt/d/1_MuchData_New/trichromatic/stokes_processed"
LOG_FILE="/tmp/stokes_preprocess.log"

while true; do
    clear
    echo "======================================"
    echo "  Stokes 向量预处理进度监控"
    echo "======================================"
    echo ""

    TOTAL=$(ls "$INPUT_DIR"/*.npy 2>/dev/null | wc -l)
    PROCESSED=$(ls "$OUTPUT_DIR"/*.npy 2>/dev/null | wc -l)
    PERCENT=$(awk "BEGIN {printf \"%.1f\", ($PROCESSED/$TOTAL)*100}")

    echo "总文件数: $TOTAL"
    echo "已处理: $PROCESSED"
    echo "进度: $PERCENT%"
    echo ""

    # 进度条
    BAR_LENGTH=50
    FILLED=$(awk "BEGIN {printf \"%.0f\", ($PROCESSED/$TOTAL)*$BAR_LENGTH}")
    printf "["
    for ((i=0; i<$FILLED; i++)); do printf "="; done
    for ((i=$FILLED; i<$BAR_LENGTH; i++)); do printf " "; done
    printf "] $PERCENT%%\n"
    echo ""

    # 预计剩余时间
    REMAINING=$(($TOTAL - $PROCESSED))
    if [ $REMAINING -gt 0 ]; then
        EST_HOURS=$(awk "BEGIN {printf \"%.1f\", ($REMAINING*10)/3600}")
        echo "预计剩余时间: $EST_HOURS 小时"
    else
        echo "✅ 处理完成！"
        break
    fi

    echo ""
    echo "最新日志:"
    echo "--------------------------------------"
    tail -5 "$LOG_FILE" 2>/dev/null | grep -v "^$"
    echo ""
    echo "按 Ctrl+C 退出监控"

    sleep 30
done
